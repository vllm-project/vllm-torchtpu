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
"""CPU unit tests for hardware-capability offline roofline HTML reports."""

from __future__ import annotations

import copy
import html as html_lib
import json
import math
import re
from dataclasses import replace as dc_replace
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    disagg_opts,
    load_locked_bundle,
    make_scenario,
    mixed_opts,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    SLO_VERDICT_RULED_OUT,
    TOPOLOGIES,
    SolveOptions,
    TrafficScenario,
    build_solve_payload,
    cli,
    render_html,
    solve_serving_plan,
    write_html,
)
from vllm_torchtpu.roofline.constants import (
    MXFP4_BYTES,
    SLO_VERDICT_UNDECIDED,
    UNKNOWN_THINK_TIME_WARNING,
)
from vllm_torchtpu.roofline.report import (
    _EMPTY_EXPLORER_TABLE_TEXT,
    _EMPTY_FAMILY_TABLE_TEXT,
    _EMPTY_POOL_TABLE_TEXT,
    JS_INTERACTIVE,
    _as_float,
    _as_int,
    _derive_default_hbm_limit_gb,
    _point_floor_output_tput,
    _pool_inline_label,
    _render_tradeoff_svg,
    _select_explorer_points,
    _summarize_pools_envelope,
    _tradeoff_view_note,
)
from vllm_torchtpu.roofline.schema import PoolVerdictQuery, pool_record_verdict

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from vllm_torchtpu.roofline import SolvePayload

_MIN_HTML_LEN = 500
_EXPECTED_AXIS_TICKS = 5
_EXPECTED_FUNNEL_STAGES = 4
_MAX_CALLOUT_RINGS = 4
_EXPECTED_PAIR_COORDS = 2
_EXPECTED_CONCURRENCY_DUPLICATES = 2
_DEFAULT_PAGE_ROWS = 15
_EXPECTED_FAMILY_ROWS = 3
_POOL_CONC_HIGH = 4
_COL_TPOT_BOUND = 4
_DF_HARD_FLOOR_IDX = 4
_COL_TTFT_BOUND = 5
_COL_TPUT_CEIL = 6
_COL_EST_INT = 7
_COL_EST_TPUT = 8
_COL_EST_QPS = 9
_COL_EST_TPOT = 10
_COL_KV_HIT = 11
_FALLBACK_FLOAT = 7.5
_FALLBACK_INT = 3
_TEST_HBM_UTILIZATION = 0.8
_GIGA_BYTES = 1e9


def _dict_val(value: object) -> dict[str, object]:
    """Narrow an untyped payload field to a mutable dictionary."""
    assert isinstance(value, dict)
    return value


def _list_dicts(value: object) -> list[dict[str, object]]:
    """Narrow an untyped sequence field to a list of mutable dictionaries."""
    assert isinstance(value, list)
    return [_dict_val(item) for item in value]


def _float_val(value: object) -> float:
    """Narrow an untyped numeric payload field to float."""
    assert isinstance(value, (int, float))
    assert not isinstance(value, bool)
    return float(value)


def _int_val(value: object) -> int:
    """Narrow an untyped integer payload field to int."""
    assert isinstance(value, int)
    assert not isinstance(value, bool)
    return value


def _section(html_text: str, section_id: str) -> str:
    """Return the inner markup of a rendered section by id or class."""
    if section_id == "assumptions-card":
        match = re.search(
            r'<section class="card assumptions-card">(.*?)</section>',
            html_text,
            re.DOTALL,
        )
    else:
        match = re.search(
            rf'<section id="{re.escape(section_id)}"[^>]*>(.*?)</section>',
            html_text,
            re.DOTALL,
        )
    assert match is not None
    return match.group(1)


def _tbody(html_text: str, tbody_id: str) -> str:
    """Return the inner markup of a rendered table body by id."""
    match = re.search(
        rf'<tbody id="{re.escape(tbody_id)}">(.*?)</tbody>', html_text, re.DOTALL
    )
    assert match is not None
    return match.group(1)


def _table_cells(tbody_html: str) -> list[list[str]]:
    """Return stripped plain-text cells for each table row in tbody_html."""
    rows: list[list[str]] = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_html, re.DOTALL):
        cells = [
            html_lib.unescape(re.sub(r"<[^>]+>", "", cell_html))
            for cell_html in re.findall(r"<td[^>]*>(.*?)</td>", row_html, re.DOTALL)
        ]
        rows.append(cells)
    return rows


def _embedded_report_payload(html_text: str) -> dict[str, object]:
    """Parse the JSON payload embedded in a rendered report."""
    match = re.search(
        r'<script type="application/json"[^>]*>(.*?)</script>', html_text, re.DOTALL
    )
    assert match is not None
    return json.loads(match.group(1))


def _assert_plotted_points_inside_frame(chart_html: str) -> None:
    """Assert every plotted layout circle lies inside the chart's axis frame."""
    frame = re.search(
        r'<rect x="(\d+)" y="(\d+)" width="(\d+)" height="(\d+)" fill="#f8fafc"',
        chart_html,
    )
    assert frame is not None
    left, top, width, height = (float(val) for val in frame.groups())
    circles = re.findall(
        r'<circle cx="([0-9.]+)" cy="([0-9.]+)" r="[0-9.]+" fill="#', chart_html
    )
    assert circles
    for center_x, center_y in circles:
        assert left <= float(center_x) <= left + width
        assert top <= float(center_y) <= top + height


def _assert_axis_ticks_distinct_and_evenly_spaced(chart_html: str) -> None:
    """Assert each axis prints 5 different tick labels one constant step apart."""
    for anchor in ("middle", "end"):
        labels = re.findall(
            rf'text-anchor="{anchor}" font-size="11.5" fill="#64748b">([^<]*)</text>',
            chart_html,
        )
        assert len(labels) == len(set(labels)) == _EXPECTED_AXIS_TICKS
        values = [float(label.replace(",", "")) for label in labels]
        steps = [upper - lower for lower, upper in pairwise(values)]
        assert min(steps) > 0.0
        assert max(steps) - min(steps) <= 1e-9 * max(steps)


def _candidates_tab_count(html_text: str) -> str:
    """Return the count text inside the candidates tab button of a rendered report."""
    tab_match = re.search(
        r'data-tab-btn="candidates">[^(<]*\(([^)]*)\)</button>', html_text
    )
    assert tab_match is not None
    return tab_match.group(1)


def _payload_with_verdicts(
    sample_payload: SolvePayload,
    verdicts: Sequence[str],
) -> dict[str, object]:
    """Return a one-concurrency payload whose layouts carry the given SLO verdicts."""
    base = copy.deepcopy(dict(sample_payload["frontier"][0]))
    points: list[dict[str, object]] = []
    for idx, verdict in enumerate(verdicts):
        point = copy.deepcopy(base)
        point["concurrency"] = 64
        point["slo_verdict"] = verdict
        _dict_val(point["decode_pool"])["kv_split"] = idx + 1
        point["bound_tpot_ms"] = 0.2 + idx / 100.0
        points.append(point)
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    payload["candidates"] = points
    payload["frontier"] = []
    payload["top_k"] = []
    payload["recommended"] = points[0]
    payload.pop("concurrency_top_k", None)
    payload.pop("bound_families_by_concurrency", None)
    payload.pop("layer1_envelope", None)
    return payload


def _disagg_solve_argv(cfg_path: Path) -> list[str]:
    """Return CLI arguments for a small pinned disaggregated solve."""
    return [
        "solve",
        "--config",
        str(cfg_path),
        "--isl",
        "1024",
        "--osl",
        "128",
        "--prefix-hit-rate",
        "0.0",
        "--accept-len",
        "1.0",
        "--concurrency",
        "4",
        "--mode",
        "disagg",
        "--prefill-topology",
        "2x2x1",
        "--decode-topology",
        "2x2x1",
        "--pd",
        "1:1",
    ]


def _make_family_entry(
    members: Sequence[dict[str, object]],
    *,
    rank: int = 1,
    family: tuple[str, str, str] = ("mixed", "2x2x1", "TP8"),
    min_envelope_tpot_ms: float | None = None,
    min_envelope_ttft_ms: float | None = None,
) -> dict[str, object]:
    """Return a serialized mesh family conforming to emit.py's family schema."""
    entry: dict[str, object] = {
        "rank": rank,
        "family": family,
        "min_bound_tpot_ms": 1.25 * rank,
        "min_bound_ttft_ms": 42.0 * rank,
        "binding": "hbm",
        "member_count": len(members),
        "members": list(members),
    }
    if min_envelope_tpot_ms is not None:
        entry["min_envelope_tpot_ms"] = min_envelope_tpot_ms
    if min_envelope_ttft_ms is not None:
        entry["min_envelope_ttft_ms"] = min_envelope_ttft_ms
    return entry


@pytest.fixture(scope="module")
def sample_payload() -> SolvePayload:
    """Return a valid physics solve payload derived from a locked basis fixture."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="chat-8k1k",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(1, 2),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="auto", max_chips=4, compute_crossovers=False),
    )
    return build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
        top_k=3,
    )


@pytest.fixture(scope="module")
def sample_html(sample_payload: SolvePayload) -> str:
    """Render HTML once for read-only structural assertions."""
    return render_html(sample_payload)


@pytest.fixture(scope="module")
def sample_embedded(sample_html: str) -> dict[str, object]:
    """Parse embedded JSON once from sample_html."""
    return _embedded_report_payload(sample_html)


@pytest.fixture(scope="module")
def disagg_payload() -> SolvePayload:
    """Return a pinned disaggregated solve payload for Qwen3.5 NVFP4."""
    bundle = load_locked_bundle("qwen3_5_397b_nvfp4.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="disagg-pinned",
        isl=1024,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(
            prefill_topology="2x2x1",
            decode_topology="2x2x1",
            pd_ratio=(1, 1),
            compute_crossovers=False,
        ),
    )
    return build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
    )


def test_report_html_is_deterministic(
    sample_payload: SolvePayload, sample_html: str
) -> None:
    """render_html produces byte-identical output across consecutive calls."""
    second_html = render_html(sample_payload)
    assert sample_html == second_html
    assert len(sample_html) > _MIN_HTML_LEN


def test_report_has_no_external_fetch(sample_html: str) -> None:
    """HTML report is fully offline: zero external stylesheets, scripts, or fetches."""
    assert "<link" not in sample_html
    assert not re.search(r"<script[^>]+src=", sample_html, re.IGNORECASE)
    assert not re.search(
        r"""(?:src|href)\s*=\s*["']https?://""", sample_html, re.IGNORECASE
    )
    assert not re.search(r"""url\(\s*["']?https?://""", sample_html, re.IGNORECASE)
    assert "@import" not in sample_html
    found_urls = re.findall(r"http://[a-zA-Z0-9./_-]+", sample_html)
    assert set(found_urls).issubset({"http://www.w3.org/2000/svg"})


def test_report_escapes_untrusted_strings(sample_payload: SolvePayload) -> None:
    """Model names, warnings, and HF diff text with script tags are escaped."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    payload["model"] = '<script>alert("xss")</script>'
    payload["warnings"] = ["<b>Unsafe warning</b>", "Normal warning"]
    payload["provenance"] = {
        "calibrated": False,
        "hf_config_diffs": [
            {
                "field": "<img src=x>",
                "hf_config": "<b>bf16</b>",
                "effective": "<script>fp8</script>",
                "source": "tpu_serving_bound",
                "reason": "<i>test</i>",
            }
        ],
    }
    html_text = render_html(payload)
    html_body, json_section = html_text.split('<script type="application/json"', 1)
    assert '<script>alert("xss")</script>' not in html_body
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_body
    assert "<b>Unsafe warning</b>" not in html_body
    assert "&lt;b&gt;Unsafe warning&lt;/b&gt;" in html_body
    assert "<img src=x>" not in html_body
    assert "&lt;img src=x&gt;" in html_body
    assert "<script>fp8</script>" not in html_body
    assert "&lt;script&gt;fp8&lt;/script&gt;" in html_body
    assert "&lt;b&gt;bf16&lt;/b&gt;" in html_body
    assert "&lt;i&gt;test&lt;/i&gt;" in html_body
    json_blob = json_section.split("</script>", 1)[0]
    assert "</" not in json_blob


def test_report_sections_headers_and_pool_glossary(
    sample_payload: SolvePayload, sample_html: str
) -> None:
    """Required pure-L1 sections, controls, headers, and conditional glossary exist."""
    for marker in (
        'id="physical-envelope"',
        'id="search-funnel"',
        'id="concurrency-controls"',
        'id="frontier-chart"',
        'id="candidate-explorer"',
        'id="limits-chart"',
        'id="memory-chart"',
        'id="pool-tables"',
        'id="roofline-data"',
        'data-plot-btn="est"',
        'data-plot-btn="bound"',
        'id="explorer-sort"',
        'id="explorer-filter"',
        'id="explorer-row-controls"',
        'id="memory-legend"',
        "<svg",
        "state=bf16",
        "Physical Envelope &amp; Bounds Summary (Layer 1)",
        "One decode step with the fewest resident sequences",
        "Concurrency",
        "Prefix Hit Rate",
        "chips",
    ):
        assert marker in sample_html
    assert "__AXIS" not in sample_html
    assert "__VISIBLE_ROWS__" not in sample_html
    assert 'id="bound-families-table"' in sample_html
    no_families_payload = dict(sample_payload)
    no_families_payload.pop("bound_families_by_concurrency", None)
    assert 'id="bound-families-table"' not in render_html(no_families_payload)
    assert sample_html.count("Free Headroom") == 1
    assert not re.search(r"<th[^>]*>\s*[ch]\s*</th>", sample_html, re.IGNORECASE)
    assert not re.search(r"\d+c / \d+h", sample_html)
    for term in (
        "Binding:",
        "Output Ceiling [bound]:",
        "KV Cap / Prefix Hit Rate:",
        "Prefix-Hit Regime [est]:",
    ):
        assert f"<strong>{term}</strong>" in sample_html

    dir_hidden_payload = dict(sample_payload)
    dir_hidden_payload["model"] = "/home/someone/configs/qwen3_5_397b_fp8.json"
    dir_hidden_html = render_html(dir_hidden_payload)
    assert "<strong>Model:</strong> qwen3_5_397b_fp8.json" in dir_hidden_html
    assert "/home/someone" not in dir_hidden_html

    no_pools_payload = dict(sample_payload)
    no_pools_payload.pop("prefill_pools", None)
    no_pools_payload.pop("decode_pools", None)
    assert "Pools tab)" not in render_html(no_pools_payload)


@pytest.mark.parametrize("case_id", ["no_slo", "slo_met", "undecided"])
def test_report_verdict_badges_and_slo_banners(
    case_id: str, sample_payload: SolvePayload
) -> None:
    """Badge text and banners follow no-SLO, met, and undecided states."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    if case_id == "no_slo":
        rec_no_slo = sample_payload["recommended"]
        assert isinstance(rec_no_slo, dict)
        floor_tput = rec_no_slo["floor_output_throughput_per_chip"]
        assert isinstance(floor_tput, (int, float))
        assert floor_tput > 0.0
        html_text = render_html(payload)
        assert "Max Output Ceiling [bound]" in html_text
        max_html_bytes = 1_000_000
        assert len(html_text.encode("utf-8")) < max_html_bytes
        tbody_html = _tbody(html_text, "explorer-tbody")
        assert "No SLO" in tbody_html
        assert "Est. Meets" not in tbody_html
        return
    if case_id == "slo_met":
        payload["scenario"] = {**dict(sample_payload["scenario"]), "tpot_slo_ms": 1.0e6}
        tbody_html = _tbody(render_html(payload), "explorer-tbody")
        assert "Est. Meets" in tbody_html
        assert "No SLO" not in tbody_html
        return

    assert sample_payload["recommended"] is not None
    rec = dict(sample_payload["recommended"])
    rec["slo_met"] = False
    rec["slo_verdict"] = "undecided"
    payload["recommended"] = rec
    payload["warnings"] = []
    html_text = render_html(payload)
    assert "UNDECIDED" in _section(html_text, "physical-envelope")
    assert "INFEASIBLE" not in _section(html_text, "physical-envelope")
    assert "recommended layout is infeasible" not in html_text


@pytest.mark.parametrize("case_id", ["ruled_out", "none_slo_unmet", "none_hbm_oom"])
def test_report_ruled_out_and_empty_infeasible_states(
    case_id: str, sample_payload: SolvePayload
) -> None:
    """Infeasible banners and empty N/A states follow ruled-out and OOM verdicts."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    if case_id == "ruled_out":
        assert sample_payload["recommended"] is not None
        rec = dict(sample_payload["recommended"])
        rec["slo_met"] = False
        rec["slo_verdict"] = SLO_VERDICT_RULED_OUT
        payload["recommended"] = rec
        payload["top_k"] = []
        payload["warnings"] = [UNKNOWN_THINK_TIME_WARNING]
        html_text = render_html(payload)
        assert "INFEASIBLE" in _section(html_text, "physical-envelope")
        assert '<div class="alert-box alert-warning">' in html_text
        assert UNKNOWN_THINK_TIME_WARNING in html_text
        assert "recommended layout is infeasible" in html_text
        return

    payload.update(
        {
            "recommended": None,
            "candidates": [],
            "frontier": [],
            "top_k": [],
            "concurrency_top_k": {},
            "bound_families_by_concurrency": {},
        }
    )
    if case_id == "none_slo_unmet":
        payload["warnings"] = [
            "SLO_UNMET: no feasible topology met latency constraints",
            UNKNOWN_THINK_TIME_WARNING,
        ]
        html_text = render_html(payload)
        assert "SLO_UNMET" in html_text
        assert UNKNOWN_THINK_TIME_WARNING in html_text
        assert "recommended layout is infeasible" in html_text
        assert "0 chips (1 host)" not in html_text
        assert "Concurrency 0 across" not in html_text
        assert "&bull; N/A" in _section(html_text, "physical-envelope")
        assert 'xmlns="http://www.w3.org/2000/svg"' in html_text
        return

    payload["warnings"] = []
    payload["search"] = {"enumerated": 10, "hbm_fit": 0, "slo_met": 0, "frontier": 0}
    oom_html = render_html(payload)
    assert "HBM memory constraints" in oom_html
    assert "recommended layout is infeasible" in oom_html


def test_report_layout_counts_agree_across_funnel_card_and_explorer(
    sample_payload: SolvePayload,
    sample_html: str,
    sample_embedded: dict[str, object],
) -> None:
    """Explorer tab, funnel, envelope card, and scope note match counts."""
    rows = _list_dicts(_dict_val(sample_embedded["explorer"])["rows"])
    search = sample_payload["search"]
    assert search is not None
    total = _int_val(search["hbm_fit"])
    assert len(rows) < total
    count_label = f"{len(rows):,} of {total:,}"
    assert _candidates_tab_count(sample_html) == count_label
    assert f"{total:,} layout-concurrency points not ruled out" in _section(
        sample_html, "physical-envelope"
    )
    assert f"Plots and lists {count_label} layout-concurrency points" in _section(
        sample_html, "frontier-chart"
    )
    assert "<code>--top-k 3</code>" in sample_html

    funnel = _section(sample_html, "search-funnel")
    assert len(re.findall(r'class="funnel-step', funnel)) == _EXPECTED_FUNNEL_STAGES
    assert "Core-Valid Grid" in funnel
    assert "Physically Legal" in funnel
    assert "HBM Fit" in funnel
    assert "Attn:" in sample_html
    assert "MoE:" in sample_html


def _funnel_case_payload(
    case_id: str, sample_payload: SolvePayload
) -> dict[str, object]:
    """Build synthetic payload for one funnel-count and scope-note scenario."""
    assert sample_payload["search"] is not None
    base_search = dict(sample_payload["search"])
    if case_id in ("slo_not_ruled_out", "slo_fallback_met"):
        verdicts = ["estimate_meets"] * 3 + ["undecided"] + ["ruled_out"] * 2
        payload = _payload_with_verdicts(sample_payload, verdicts)
        payload["scenario"] = {**dict(sample_payload["scenario"]), "tpot_slo_ms": 50.0}
        payload["top_k_limit"] = 3
        search = {**base_search, "hbm_fit": 10, "slo_met": 5}
        search.pop("not_ruled_out", None)
        if case_id == "slo_not_ruled_out":
            search["not_ruled_out"] = 7
        payload["search"] = search
        return payload
    if case_id in ("all_matched_funnel", "no_search_uncapped"):
        payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 6)
        payload["search"] = (
            {**base_search, "hbm_fit": 6, "not_ruled_out": 6}
            if case_id == "all_matched_funnel"
            else None
        )
        return payload
    if case_id == "no_search_capped_80_of_120":
        payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 120)
        payload["search"] = None
        return payload
    if case_id in ("all_ruled_out", "empty_candidates"):
        payload = _payload_with_verdicts(sample_payload, ["ruled_out"] * 3)
        payload["scenario"] = {**dict(sample_payload["scenario"]), "tpot_slo_ms": 0.01}
        payload["search"] = {
            **base_search,
            "hbm_fit": 3,
            "slo_met": 0,
            "not_ruled_out": 0,
        }
        if case_id == "empty_candidates":
            payload.update({"candidates": [], "recommended": None})
        return payload
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 2)
    cands = _list_dicts(payload["candidates"])
    payload["top_k_limit"] = 3
    payload["search"] = {**base_search, "hbm_fit": 9, "not_ruled_out": 9}
    if case_id == "top_k_with_ref_and_family":
        payload["reference"] = {"found": True, "point": cands[1]}
        payload["bound_families_by_concurrency"] = {
            "64": [_make_family_entry([cands[0]])]
        }
    return payload


@pytest.mark.parametrize(
    ("case_id", "expected_tab", "expected_snippets"),
    [
        (
            "slo_not_ruled_out",
            "4 of 7 not ruled out",
            [
                "7 layout-concurrency points not ruled out across 1 concurrency",
                "Plots and lists 4 of 7",
                "<code>--top-k 3</code>",
                "2 ruled-out points are listed after them",
            ],
        ),
        (
            "slo_fallback_met",
            "4 of 5 not ruled out",
            ["5 layout-concurrency points not ruled out across 1 concurrency"],
        ),
        (
            "all_matched_funnel",
            "6",
            ["All 6 layout-concurrency points that are not ruled out are plotted"],
        ),
        (
            "no_search_uncapped",
            "6",
            [
                "Plots and lists the 6 layout-concurrency points carried in "
                "the payload",
                "6 layout-concurrency points carried in the payload are not ruled out",
            ],
        ),
        (
            "no_search_capped_80_of_120",
            "80 of 120",
            [
                "Plots and lists 80 of 120 layout-concurrency points carried "
                "in the payload",
                "120 layout-concurrency points carried in the payload are not "
                "ruled out",
            ],
        ),
        (
            "all_ruled_out",
            "0 not ruled out",
            [
                "No layout-concurrency point passes the bound check.",
                "3 ruled-out points are plotted and listed.",
            ],
        ),
        (
            "empty_candidates",
            "0 not ruled out",
            ["No layout-concurrency point is left to plot."],
        ),
        (
            "top_k_plain",
            "2 of 9",
            ["the Pareto-marked layouts)."],
        ),
        (
            "top_k_with_ref_and_family",
            "2 of 9",
            ["the reference layout, and one layout per mesh family)."],
        ),
    ],
)
def test_report_funnel_counts_and_scope_note(
    case_id: str,
    expected_tab: str,
    expected_snippets: list[str],
    sample_payload: SolvePayload,
) -> None:
    """Tab counts and scope notes agree across funnel, top_k, and empty states."""
    payload = _funnel_case_payload(case_id, sample_payload)

    html_text = render_html(payload)
    assert _candidates_tab_count(html_text) == expected_tab
    for snippet in expected_snippets:
        assert snippet in html_text
    if case_id == "all_matched_funnel":
        assert ' style="display:none;">Show All (6)</button>' in html_text
    elif case_id == "no_search_uncapped":
        assert "All 6" not in html_text
    elif case_id == "all_ruled_out":
        assert "All 0" not in html_text
    elif case_id == "empty_candidates":
        assert "passes the bound check" not in html_text


@pytest.mark.parametrize(
    ("case_id", "expected_concs"),
    [
        ("default_conc_populated", ["128"]),
        ("default_conc_missing", []),
        ("no_default_conc_ascending", ["64", "128"]),
    ],
)
def test_family_tab_first_paint(
    case_id: str,
    expected_concs: list[str],
    sample_payload: SolvePayload,
) -> None:
    """Static family table first paint matches the default concurrency rules."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 2)
    low_point, high_point = _list_dicts(payload["candidates"])
    high_point["concurrency"] = 128
    if case_id == "default_conc_populated":
        payload["bound_families_by_concurrency"] = {
            "64": [_make_family_entry([low_point])],
            "128": [_make_family_entry([high_point])],
        }
    elif case_id == "default_conc_missing":
        payload["bound_families_by_concurrency"] = {
            "64": [_make_family_entry([low_point])]
        }
    else:
        payload["candidates"] = []
        payload["frontier"] = []
        payload["top_k"] = []
        payload["recommended"] = None
        payload["bound_families_by_concurrency"] = {
            "128": [_make_family_entry([])],
            "64": [_make_family_entry([])],
        }

    html_text = render_html(payload)
    family_tbody = _tbody(html_text, "families-tbody")
    assert re.findall(r"<code>c=(\d+)</code>", family_tbody) == expected_concs
    if case_id == "default_conc_missing":
        assert "No mesh families at this concurrency" in family_tbody


def _svg_circle_center(markup: str) -> tuple[str, str]:
    """Extract (cx, cy) pixel tuple from an SVG circle attribute fragment."""
    found = re.search(r'cx="([0-9.]+)" cy="([0-9.]+)"', markup)
    assert found is not None
    return found.group(1), found.group(2)


def _extract_chart_point_and_rings(
    chart_sec: str,
) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Collect plotted point centers and callout rings keyed by stroke color."""
    point_centers = {
        title.rsplit(", ", 1)[1]: _svg_circle_center(attrs)
        for attrs, title in re.findall(
            r'<circle ([^>]*style="cursor:pointer")><title>([^<]*)</title>', chart_sec
        )
    }
    rings: dict[str, str] = {}
    for attrs in re.findall(r'<circle ([^>]*r="9.5"[^>]*)/>', chart_sec):
        stroke_match = re.search(r'stroke="(#[0-9a-f]{6})"', attrs)
        assert stroke_match is not None
        rings[stroke_match.group(1)] = attrs
    return point_centers, rings


@pytest.mark.parametrize("tpot_slo_ms", [None, 50.0])
def test_tradeoff_legend_and_callouts(
    tpot_slo_ms: float | None,
    sample_payload: SolvePayload,
) -> None:
    """Legend, callout rings, tie rules, overlap note, and exclusions match."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 3)
    cands = _list_dicts(payload["candidates"])
    payload["scenario"] = {
        **dict(sample_payload["scenario"]),
        "tpot_slo_ms": tpot_slo_ms,
    }
    estimates = ((100.0, 10.0), (300.0, 20.0), (300.0, 30.0))
    for point, (throughput, interactivity) in zip(cands, estimates, strict=True):
        point["output_throughput_per_chip"] = throughput
        point["est_interactivity_tok_s"] = interactivity
    cands[1]["slo_verdict"] = (
        "undecided" if tpot_slo_ms is not None else "estimate_meets"
    )
    payload["reference"] = {"found": True, "point": cands[2]}

    html_text = render_html(payload)
    legend = _dict_val(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["legend"]
    )
    static_legend = re.search(r'<div id="tradeoff-legend"[^>]*>(.*?)</div>', html_text)
    assert static_legend is not None
    assert html_lib.unescape(static_legend.group(1)) == str(legend["est"])
    expected_colors = (
        "Blue: Est. Meets · Amber: Undecided · Grey: Ruled Out"
        if tpot_slo_ms is not None
        else "No SLO set: every plotted layout passed the HBM fit"
    )
    assert all(expected_colors in str(text) for text in legend.values())
    assert "Rings: Reference / Max Est. Output ·" in str(legend["est"])
    assert "Rings: Reference / Min Bound TPOT / Max Output Ceiling ·" in str(
        legend["bound"]
    )

    chart_sec = _section(html_text, "frontier-chart")
    assert ">Reference<" in chart_sec
    assert ">Max Est. Output<" in chart_sec
    assert ">Min Bound TPOT<" not in chart_sec

    point_centers, rings = _extract_chart_point_and_rings(chart_sec)
    assert _svg_circle_center(rings["#d97706"]) == point_centers["20.0 tok/s"]
    assert _svg_circle_center(rings["#7c3aed"]) == point_centers["30.0 tok/s"]
    assert 'stroke-dasharray="3,2"' in rings["#7c3aed"]
    assert "stroke-dasharray" not in rings["#d97706"]

    # Two layouts tied on (100.0, 100.0) overlap, and throughput ties skip envelope.
    cands[0]["output_throughput_per_chip"] = 100.0
    cands[1]["output_throughput_per_chip"] = 100.0
    cands[0]["est_interactivity_tok_s"] = 30.0
    cands[1]["est_interactivity_tok_s"] = 20.0
    cands[2]["output_throughput_per_chip"] = 200.0
    cands[2]["est_interactivity_tok_s"] = 10.0
    payload["reference"] = None
    overlap_html = render_html(payload)
    overlap_chart = _section(overlap_html, "frontier-chart")
    envelope = re.search(r'<polyline points="([^"]*)"', overlap_chart)
    assert envelope is not None
    assert len(envelope.group(1).split()) == _EXPECTED_PAIR_COORDS
    overlap_legend = _dict_val(
        _dict_val(_embedded_report_payload(overlap_html)["explorer"])["legend"]
    )
    assert "Rings: Max Est. Output ·" in str(overlap_legend["est"])

    # Coincident coordinates trigger overlap view note; all ruled_out omits polyline.
    cands[0]["est_interactivity_tok_s"] = 20.0
    for point in cands:
        point["slo_verdict"] = SLO_VERDICT_RULED_OUT
    ruled_chart = _section(render_html(payload), "frontier-chart")
    assert "2 distinct plot positions; layouts with identical" in ruled_chart
    assert "<polyline" not in ruled_chart


@pytest.mark.parametrize(
    ("est_interactivity", "est_throughput"),
    [
        (151.8, 89449.8),
        (299.1, 25205.2),
        (852.7, 7804.2),
        (455.2, 6311.4),
        (0.26, 0.011),
        (0.012, 0.0004),
        (7.9, 21.0),
    ],
)
def test_tradeoff_points_stay_inside_plot_frame(
    sample_payload: SolvePayload,
    est_interactivity: float,
    est_throughput: float,
) -> None:
    """Every plotted layout sits inside the axis frame for any data maximum."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    point = copy.deepcopy(dict(sample_payload["frontier"][0]))
    point["concurrency"] = 64
    point["est_interactivity_tok_s"] = est_interactivity
    point["output_throughput_per_chip"] = est_throughput
    payload["candidates"] = [point]
    payload["frontier"] = [point]
    payload["top_k"] = []
    payload["recommended"] = point
    chart = _section(render_html(payload), "frontier-chart")
    _assert_plotted_points_inside_frame(chart)
    _assert_axis_ticks_distinct_and_evenly_spaced(chart)


def test_frontier_chart_plots_per_concurrency_envelope_without_label_overlap(
    sample_payload: SolvePayload,
) -> None:
    """Per-concurrency chart keeps undecided points with non-overlapping labels."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    base = copy.deepcopy(dict(sample_payload["frontier"][0]))
    low_inter_pt = copy.deepcopy(base)
    low_inter_pt["concurrency"] = 64
    low_inter_pt["est_interactivity_tok_s"] = 1000.0
    low_inter_pt["output_throughput_per_chip"] = 2500.0
    _dict_val(low_inter_pt["decode_pool"])["tp"] = 8
    _dict_val(low_inter_pt["decode_pool"])["dp"] = 1
    high_tput_pt = copy.deepcopy(base)
    high_tput_pt["concurrency"] = 64
    high_tput_pt["est_interactivity_tok_s"] = 1000.0
    high_tput_pt["output_throughput_per_chip"] = 10000.0
    _dict_val(high_tput_pt["decode_pool"])["tp"] = 4
    _dict_val(high_tput_pt["decode_pool"])["dp"] = 2
    undecided_pt = copy.deepcopy(base)
    undecided_pt["concurrency"] = 64
    undecided_pt["est_interactivity_tok_s"] = 200.0
    undecided_pt["output_throughput_per_chip"] = 40000.0
    undecided_pt["slo_verdict"] = "undecided"
    _dict_val(undecided_pt["decode_pool"])["tp"] = 2
    _dict_val(undecided_pt["decode_pool"])["dp"] = 4
    payload["frontier"] = (low_inter_pt, high_tput_pt, undecided_pt)
    payload["candidates"] = (low_inter_pt, high_tput_pt, undecided_pt)
    payload["top_k"] = []
    payload["recommended"] = high_tput_pt

    chart = _section(render_html(payload), "frontier-chart")
    assert "Est. Interactivity (tok/s)</text>" in chart
    assert "Est. Output Throughput per Chip (tok/s/chip)</text>" in chart
    assert "TPOT bound=" in chart
    match = re.search(r'<polyline points="([^"]+)"', chart)
    assert match is not None
    coords = [
        tuple(float(val) for val in pair.split(",")) for pair in match.group(1).split()
    ]
    assert len(coords) == _EXPECTED_PAIR_COORDS
    assert coords[0][0] < coords[1][0]
    assert coords[0][1] < coords[1][1]

    rects = [
        (float(x), float(y), float(x) + float(w), float(y) + float(h))
        for x, y, w, h in re.findall(
            r'<rect x="([0-9.]+)" y="([0-9.]+)" width="([0-9.]+)" '
            r'height="([0-9.]+)" rx="4" fill="#ffffff"',
            chart,
        )
    ]
    for idx, (left_x, top_y, right_x, bot_y) in enumerate(rects):
        for o_left, o_top, o_right, o_bot in rects[idx + 1 :]:
            assert not (
                left_x < o_right
                and right_x > o_left
                and top_y < o_bot
                and bot_y > o_top
            )


def test_explorer_cells_round_each_value_once(
    sample_payload: SolvePayload,
) -> None:
    """Cells round half-up once and clamp out-of-range scalars through render_html."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"])
    point = _list_dicts(payload["candidates"])[0]
    point["bound_tpot_ms"] = 0.27449
    point["bound_ttft_ms"] = 26.5495
    point["est_interactivity_tok_s"] = 12.349
    point["est_tpot_ms"] = 11.8949
    point["floor_output_throughput_per_chip"] = 1234.26
    html_text = render_html(payload)
    row = _list_dicts(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["rows"]
    )[0]
    assert (row["bt"], row["btt"], row["ei"], row["etp"]) == (0.274, 26.55, 12.3, 11.89)
    cells = _table_cells(_tbody(html_text, "explorer-tbody"))[0]
    assert (
        cells[_COL_TPOT_BOUND],
        cells[_COL_TTFT_BOUND],
        cells[_COL_TPUT_CEIL].split()[0],
        cells[_COL_EST_INT],
        cells[_COL_EST_TPOT],
    ) == ("0.274", "26.55", "1,234.3", "12.3", "11.89")
    point_title = re.search(r"<title>([^<]*)</title></circle>", html_text)
    assert point_title is not None
    assert "TPOT bound=0.274 ms" in point_title.group(1)
    assert point_title.group(1).endswith(", 12.3 tok/s")

    # Clamping [0, 1e12], half-up on 0.15/0.125, and small-value tick decimals.
    clamp_payload = _payload_with_verdicts(sample_payload, ["estimate_meets"])
    clamp_point = _list_dicts(clamp_payload["candidates"])[0]
    clamp_point["est_interactivity_tok_s"] = -0.04
    clamp_point["output_throughput_per_chip"] = 2.0e12
    clamp_point["output_throughput_per_slice"] = None
    clamp_point["floor_output_throughput_per_chip"] = 2.0e12
    clamp_payload["single_host_fit"] = {
        "feasible": True,
        "status": "FEASIBLE",
        "reason": "Half-up check",
        "hbm_used_gb": 0.15,
        "hbm_limit_gb": 0.125,
        "best_parallelism": "TP8",
    }
    clamp_html = render_html(clamp_payload)
    clamp_cells = _table_cells(_tbody(clamp_html, "explorer-tbody"))[0]
    assert clamp_cells[_COL_EST_INT] == "0.0"
    assert clamp_cells[_COL_EST_TPUT] == "1,000,000,000,000.0"
    sh_card = _section(clamp_html, "single-host-fit")
    assert "<code>0.2 GB</code> / <code>0.1 GB</code>" in sh_card

    tick_payload = _payload_with_verdicts(sample_payload, ["estimate_meets"])
    _list_dicts(tick_payload["candidates"])[0]["est_interactivity_tok_s"] = 0.9
    tick_chart = _section(render_html(tick_payload), "frontier-chart")
    assert ">0.25<" in tick_chart
    assert ">0.50<" in tick_chart
    assert ">0.75<" in tick_chart


def test_report_keeps_exact_leaders_of_every_sort_when_rows_are_capped(
    sample_payload: SolvePayload,
) -> None:
    """A capped explorer still embeds the true first 15 layouts of each sort key."""
    num_layouts, leaders = 200, _DEFAULT_PAGE_ROWS
    base = copy.deepcopy(dict(sample_payload["frontier"][0]))
    variants: list[dict[str, object]] = []
    for idx in range(num_layouts):
        point = copy.deepcopy(base)
        point["concurrency"] = 64
        point["slo_verdict"] = "estimate_meets"
        _dict_val(point["decode_pool"])["kv_split"] = idx + 1
        point["bound_tpot_ms"] = 0.2 + ((idx * 53) % num_layouts) / 1000.0
        point["floor_output_throughput_per_chip"] = (
            5000.0 + ((idx * 29) % num_layouts) * 10
        )
        point["output_throughput_per_chip"] = 1000.0 + ((idx * 37) % num_layouts)
        point["est_interactivity_tok_s"] = 10.0 + ((idx * 91) % num_layouts)
        _dict_val(point["decode_pool"])["hbm_used_gb"] = (
            40.0 + ((idx * 71) % num_layouts) / 10
        )
        variants.append(point)
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    payload["candidates"] = variants
    payload["frontier"] = []
    payload["top_k"] = []
    payload["top_k_limit"] = None
    payload["recommended"] = variants[0]
    reference_point = max(
        variants, key=lambda point: _float_val(point["bound_tpot_ms"])
    )
    payload["reference"] = {"found": True, "point": reference_point}
    payload.pop("concurrency_top_k", None)
    payload.pop("bound_families_by_concurrency", None)
    assert sample_payload["search"] is not None
    payload["search"] = {
        **dict(sample_payload["search"]),
        "core_grid": num_layouts,
        "enumerated": num_layouts,
        "hbm_fit": num_layouts,
        "not_ruled_out": num_layouts,
    }

    html_text = render_html(payload)
    rows = _list_dicts(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["rows"]
    )
    assert len(rows) < num_layouts
    assert f"({len(rows):,} of {num_layouts:,})</button>" in html_text
    assert f"up to {len(rows)} per concurrency" in html_text
    assert 'class="pill-btn">Show All (' in html_text
    chart = _section(html_text, "frontier-chart")
    assert chart.count('style="cursor:pointer"') == len(rows)
    sort_fields = (
        ("bt", "bound_tpot_ms", False, 3),
        ("fc", "floor_output_throughput_per_chip", True, 1),
        ("et", "output_throughput_per_chip", True, 1),
        ("ei", "est_interactivity_tok_s", True, 1),
    )
    for row_field, point_field, descending, digits in sort_fields:
        true_leaders = sorted(
            (round(_float_val(point[point_field]), digits) for point in variants),
            reverse=descending,
        )[:leaders]
        embedded_values = {row[row_field] for row in rows}
        assert set(true_leaders) <= embedded_values
    lowest_hbm = sorted(
        round(_float_val(_dict_val(point["decode_pool"])["hbm_used_gb"]), 2)
        for point in variants
    )[:leaders]
    assert set(lowest_hbm) <= {row["hbm"] for row in rows}

    tbody_html = _tbody(html_text, "explorer-tbody")
    row_cells = _table_cells(tbody_html)
    assert len(row_cells) == leaders + 1
    assert [cells[_COL_TPOT_BOUND] for cells in row_cells[:leaders]] == [
        f"0.2{step:02d}" for step in range(leaders)
    ]
    assert [row["ref"] for row in rows].index(True) == len(rows) - 1
    assert row_cells[-1][0] == str(len(rows))
    static_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_html, re.DOTALL)
    assert "REF" in static_rows[-1]
    assert all("REF" not in row for row in static_rows[:-1])


def test_report_embeds_explorer_rows_only_and_strips_family_members(
    sample_payload: SolvePayload,
) -> None:
    """The page embeds explorer rows, not raw candidate lists or family members."""
    payload: dict[str, object] = dict(sample_payload)
    cands = sample_payload["candidates"]
    base_cand = cands[0] if cands else {}
    payload["candidates"] = [dict(base_cand) for _ in range(3000)]
    payload["bound_families_by_concurrency"] = {
        "128": [
            {
                "rank": idx,
                "family": ("mixed", "2x2x1", f"TP{idx}"),
                "min_bound_tpot_ms": 1.25,
                "min_bound_ttft_ms": 42.0,
                "binding": "hbm",
                "member_count": 20,
                "members": [dict(base_cand) for _ in range(20)],
            }
            for idx in range(1, 51)
        ]
    }
    html_text = render_html(payload)
    match = re.search(
        r'<script type="application/json"[^>]*>(.*?)</script>', html_text, re.DOTALL
    )
    assert match is not None
    raw_json = match.group(1)

    def _reject_constant(val: str) -> object:
        """Fail immediately on non-finite JSON constants such as NaN/Infinity."""
        msg = f"Unexpected non-finite JSON constant: {val}"
        raise AssertionError(msg)

    embedded = json.loads(raw_json, parse_constant=_reject_constant)
    assert "candidates" not in embedded
    assert "top_k" not in embedded
    single_copy: dict[str, object] = dict(payload)
    single_copy["candidates"] = [dict(base_cand)]
    rows_single_copy = _list_dicts(
        _dict_val(_embedded_report_payload(render_html(single_copy))["explorer"])[
            "rows"
        ]
    )
    assert len(embedded["explorer"]["rows"]) == len(rows_single_copy)
    families = embedded["bound_families_by_concurrency"]["128"]
    assert all("members" not in family_entry for family_entry in families)
    assert all("sample_members" in family_entry for family_entry in families)


def test_limits_chart_serial_op_overhead_family_overflow_and_single_host_hbm(
    sample_payload: SolvePayload,
) -> None:
    """Limits chart, mesh family members, and single-host HBM use real schemas."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    hbm_limit_gb = round(CHIPS["tpu7x"].hbm_bytes / 1e9, 2)
    payload["single_host_fit"] = {
        "feasible": True,
        "status": "FEASIBLE",
        "reason": "Fits on 1 host",
        "hbm_used_gb": 61.56,
        "hbm_limit_gb": hbm_limit_gb,
        "best_parallelism": "TP8",
        "topology": "2x2x1",
        "chips_per_host": 4,
        "cores_per_host": 8,
    }
    default_conc_key = str(
        max(_int_val(cand["concurrency"]) for cand in sample_payload["candidates"])
    )
    member_one = copy.deepcopy(dict(sample_payload["frontier"][0]))
    member_two = copy.deepcopy(member_one)
    _dict_val(member_two["decode_pool"])["tp"] = 4
    _dict_val(member_two["decode_pool"])["dp"] = 2
    member_three = copy.deepcopy(member_one)
    _dict_val(member_three["decode_pool"])["kv_split"] = 2
    payload["bound_families_by_concurrency"] = {
        default_conc_key: [
            _make_family_entry(
                [member_one, member_two, member_three],
                rank=1,
                family=("mixed", "2x2x1", "TP8"),
            ),
            _make_family_entry(
                [member_one, member_two],
                rank=2,
                family=("mixed", "2x2x1", "TP4"),
            ),
            _make_family_entry(
                [member_three],
                rank=3,
                family=("mixed", "2x2x1", "TP2"),
            ),
        ]
    }
    html_text = render_html(payload)
    limits_sec = _section(html_text, "limits-chart")
    assert "Serial Op Overhead" in limits_sec
    assert "The table's <code>Binding</code> column reflects the operating batch" in (
        limits_sec
    )
    sh_sec = _section(html_text, "single-host-fit")
    assert "HBM LEGAL (NOT RULED OUT)" in sh_sec
    assert "Fits on 1 host" in sh_sec
    assert (
        f"HBM Footprint: <code>61.6 GB</code> / "
        f"<code>{hbm_limit_gb:.1f} GB</code> limit" in sh_sec
    )
    assert "Sample Single-Host Layout: <code>TP8</code>" in sh_sec

    family_cells = _table_cells(_tbody(html_text, "families-tbody"))
    assert len(family_cells) == _EXPECTED_FAMILY_ROWS
    assert family_cells[0][-1].startswith("3 (")
    assert family_cells[0][-1].endswith(", +1 more)")
    assert family_cells[1][-1].startswith("2 (")
    assert "+1 more" not in family_cells[1][-1]
    assert family_cells[2][-1].startswith("1 (")

    # When best_parallelism is None, single-host fit renders N/A rather than None.
    na_payload = copy.deepcopy(dict(sample_payload))
    na_payload["single_host_fit"] = {
        "feasible": False,
        "status": "REJECTED",
        "reason": "Exceeds single-host HBM",
        "hbm_used_gb": 120.0,
        "hbm_limit_gb": hbm_limit_gb,
        "best_parallelism": None,
    }
    na_sec = _section(render_html(na_payload), "single-host-fit")
    assert "Sample Single-Host Layout: <code>N/A</code>" in na_sec
    assert "<code>None</code>" not in na_sec


def test_render_html_clean_svg_full_hbm_and_dynamic_chip_spec(
    sample_payload: SolvePayload,
) -> None:
    """Verify clean SVG formatting, full physical HBM spec, and dynamic chip_spec."""
    tpu7x_hbm_gb = CHIPS["tpu7x"].hbm_bytes / 1e9
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    rec = payload.get("recommended")
    if isinstance(rec, dict) and isinstance(rec.get("decode_pool"), dict):
        rec["decode_pool"].pop("hbm_limit_gb", None)
    html_text = render_html(payload)
    assert "</text>'" not in html_text
    assert f"{tpu7x_hbm_gb:.2f} GB" in html_text
    assert "Assumptions, Hardware Specs" in html_text

    custom_chip = dc_replace(
        CHIPS["tpu7x"],
        name="custom_tpu_v6",
        hbm_bytes=32_000_000_000,
        chips_per_host=1,
        fp4_flops=4.6e15,
        int8_flops=2.3e15,
    )
    custom_payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    custom_payload["chip"] = "custom_tpu_v6"
    custom_payload["chip_spec"] = {
        "name": custom_chip.name,
        "hbm_bytes": custom_chip.hbm_bytes,
        "hbm_bw": custom_chip.hbm_bw,
        "bf16_flops": custom_chip.bf16_flops,
        "fp8_flops": custom_chip.fp8_flops,
        "fp4_flops": custom_chip.fp4_flops,
        "int8_flops": custom_chip.int8_flops,
        "vector_flops": custom_chip.vector_flops,
        "chips_per_host": 1,
        "vmem_bytes": custom_chip.vmem_bytes,
        "ici_link_bw": custom_chip.ici_link_bw,
        "ici_bw": custom_chip.ici_bw,
        "ici_hop_latency_s": custom_chip.ici_hop_latency_s,
    }
    custom_html = render_html(custom_payload)
    assert "custom_tpu_v6 Per-Core Specs:" in custom_html
    assert "32.0 GB" in custom_html
    assert "FP4" in custom_html
    assert "INT8" in custom_html
    assert "Vector" in custom_html
    assert "1 chip / 1 host" in custom_html
    assert "supports_int8_matmul" in custom_html


def test_report_renders_optional_reserve_provenance_assumptions_and_families(
    sample_payload: SolvePayload,
    sample_embedded: dict[str, object],
) -> None:
    """Verify guarded rendering when HBM reserve, provenance, and families exist."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    reserve_gb = 12.0
    expected_usable = CHIPS["tpu7x"].hbm_bytes / 1e9 - reserve_gb
    payload["hbm_reserve_gb"] = reserve_gb
    payload["single_host_fit"] = {
        "feasible": True,
        "status": "FEASIBLE",
        "reason": "Fits within reserved HBM",
        "hbm_used_gb": 50.0,
        "hbm_limit_gb": expected_usable,
        "best_parallelism": "TP8",
    }
    payload["provenance"] = {
        "calibrated": False,
        "basis": "Analytical bounds and uncalibrated serial estimates",
        "ranking_basis": "bound_ordered_handoff",
        "supplied_values": [
            {
                "name": "hbm_reserve_gb",
                "flag": "--hbm-reserve-gb",
                "value": reserve_gb,
                "kind": "assumed",
                "unit": "GB",
            },
            {
                "name": "kv_dtype",
                "flag": "--kv-dtype",
                "value": "fp8",
                "kind": "config",
                "unit": "dtype",
            },
        ],
    }
    payload["solver_assumptions"] = [
        {"name": "moe_activation", "value": "dense_fallback", "kind": "derived"},
    ]
    sample_point = copy.deepcopy(dict(sample_payload["frontier"][0]))
    default_conc_key = str(_dict_val(sample_embedded["explorer"])["default_conc"])
    payload["bound_families_by_concurrency"] = {
        default_conc_key: [
            _make_family_entry(
                [sample_point],
                min_envelope_tpot_ms=1.45,
                min_envelope_ttft_ms=48.5,
            )
        ]
    }
    html_text = render_html(payload)
    assert f"{expected_usable:.2f} GB" in html_text
    assert f"minus <code>{reserve_gb:.2f} GB</code> HBM reserve" in html_text
    assert "HBM Workspace Reserve:" in html_text
    assert "HBM LEGAL (NOT RULED OUT)" in html_text
    assert "--hbm-reserve-gb=12.0</code> GB" in html_text
    assert "--kv-dtype=fp8</code>" in html_text
    assert "--kv-dtype=fp8</code> dtype" not in html_text
    assert "bound_ordered_handoff" in html_text
    assert "Solver Assumptions:" in html_text
    assert "moe_activation=dense_fallback" in html_text
    assert 'id="bound-families-table"' in html_text
    family_tbody = _tbody(html_text, "families-tbody")
    assert "mixed | 2x2x1 | TP8" in family_tbody
    assert "1.250" in family_tbody
    assert "1.450 / 48.50" in family_tbody


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
@pytest.mark.parametrize("accept_len", [1.0, 3.0])
def test_report_bounds_limits_bars_and_accept_len_across_locked_fixtures(
    fixture_name: str,
    accept_len: float,
) -> None:
    """Verify positive TPOT bounds <= est TPOT and split limits bars on all models."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="report-bounds-check",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=accept_len,
        think_time_s=0.0,
        concurrencies=(1, 8),
        kv_working_set_turns=1.0,
        spec_tokens=3 if accept_len > 1.0 else None,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    payload = build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
        top_k=None,
    )
    html_text = render_html(payload)
    row_cells = _table_cells(_tbody(html_text, "explorer-tbody"))
    assert row_cells
    for cells in row_cells:
        tpot_bound = float(cells[_COL_TPOT_BOUND].replace(",", ""))
        tpot_est = float(cells[_COL_EST_TPOT].replace(",", ""))
        assert 0.0 < tpot_bound <= tpot_est + 1e-6

    limits_sec = _section(html_text, "limits-chart")
    assert "PHYSICAL LOWER BOUNDS [bound_*]" in limits_sec
    assert "SERIAL ESTIMATE OVERHEAD [est_*]" in limits_sec
    bar_vals = {
        label: (float(width_str), float(ms_str))
        for width_str, label, ms_str in re.findall(
            r'width="([0-9.]+)"[^>]*><title>([^:]+): ([0-9.]+) ms</title>',
            limits_sec,
        )
    }
    assert "Hard Floor" in bar_vals
    hard_ms = bar_vals["Hard Floor"][1]
    for bound_name in ("HBM Bound", "MatMul Bound", "Vector Bound", "Collective Bound"):
        width_px, val_ms = bar_vals[bound_name]
        assert val_ms <= hard_ms + 1e-3
        if val_ms == 0.0:
            assert width_px == 0.0

    frontier_sec = _section(html_text, "frontier-chart")
    ring_count = len(re.findall(r'<circle [^>]*r="9\.5" fill="none"', frontier_sec))
    assert ring_count <= _MAX_CALLOUT_RINGS
    _assert_plotted_points_inside_frame(frontier_sec)


def test_report_pins_disagg_edge_guards_and_cli_html_output(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
    disagg_payload: SolvePayload,
) -> None:
    """Verify P:D pin display, dtype formatting, edge guards, write_html, and CLI."""
    cfg_path = locked_config_path("qwen3_5_397b_nvfp4.json")
    out_html = tmp_path / "out_report.html"
    exit_code = cli.main([*_disagg_solve_argv(cfg_path), "--html", str(out_html)])
    assert exit_code == 0
    capsys.readouterr()
    assert out_html.is_file()
    html_text = out_html.read_text(encoding="utf-8")
    assert "P:D=1:1" in html_text
    assert "<th>Prefill Pool</th>" in html_text
    assert "<th>Decode Pool</th>" in html_text
    assert 'id="single-host-fit"' not in html_text
    assert str(cfg_path.parent) not in html_text
    assert "<th>TPOT Bound (ms) [bound]</th>" in html_text
    pool_tables = html_text[html_text.index('id="pool-tables"') :]
    pool_tables = pool_tables[: pool_tables.index('id="limits-chart"')]
    assert "<th>TPOT Floor (ms)</th><th>TTFT Floor (ms)</th>" in pool_tables
    assert "<th>TPOT Bound" not in pool_tables
    assert "TPOT Floor (Decode Pools tab)" in html_text
    assert "TTFT floor is the same at every concurrency" in pool_tables
    assert "act=a4" in html_text
    assert "state=bf16" in html_text

    mutated: dict[str, object] = copy.deepcopy(dict(disagg_payload))
    mutated["has_moe"] = False
    dtypes_map = _dict_val(mutated["dtypes"])
    dtypes_map["w_expert"] = MXFP4_BYTES
    dtypes_map["w_expert_dtype"] = "mxfp4"
    first_cand = copy.deepcopy(dict(disagg_payload["candidates"][0]))
    first_cand["effective_prefix_hit_rate"] = None
    first_cand["decode_effective_prefix_hit_rate"] = None
    _dict_val(first_cand["decode_pool"])["hbm_limit_gb"] = 0.0
    _dict_val(first_cand["decode_pool"])["hbm_used_gb"] = 150.0
    mutated["candidates"] = [first_cand]
    mutated["frontier"] = []
    mutated["top_k"] = []
    mutated["concurrency_top_k"] = {}
    mutated["bound_families_by_concurrency"] = {}
    mutated["recommended"] = first_cand
    mutated["hbm_reserve_gb"] = 1000.0
    dest_path = write_html(mutated, tmp_path / "edge.html")
    edge_html = dest_path.read_text(encoding="utf-8")
    assert f"{MXFP4_BYTES:.6g}B" in edge_html
    disagg_kv_hit_col = _COL_KV_HIT + 1
    assert _table_cells(_tbody(edge_html, "explorer-tbody"))[0][
        disagg_kv_hit_col
    ].endswith(" / -")
    assert "MoE pools show Attention axes" not in edge_html
    assert "150.0 / 0.0 GB (0%)" in _section(edge_html, "memory-chart")


def test_pool_tabs_list_each_concurrency_by_floor(
    disagg_payload: SolvePayload,
) -> None:
    """A pool tab keeps each concurrency's 15 lowest-floor pools, lowest first."""
    payload: dict[str, object] = copy.deepcopy(dict(disagg_payload))
    payload["scenario"] = {**dict(disagg_payload["scenario"]), "tpot_slo_ms": 0.5}
    template = disagg_payload["decode_pools"][0]

    def _decode_pool(
        concurrency: int,
        floor_ms: float | None,
        throughput: float,
        *,
        slo_met: bool = True,
    ) -> dict[str, object]:
        """Build synthetic decode pool record with chosen floor and throughput."""
        record = copy.deepcopy(dict(template))
        record["concurrency"] = concurrency
        record["tpot_floor_ms"] = floor_ms
        record["output_throughput_per_chip"] = throughput
        record["slo_met"] = slo_met
        return record

    pools_per_concurrency, kept = 40, _DEFAULT_PAGE_ROWS
    regular_floors = {
        concurrency: [
            concurrency + ((idx * 17) % pools_per_concurrency) / 10
            for idx in range(pools_per_concurrency)
        ]
        for concurrency in (2, 4)
    }
    records = [
        _decode_pool(concurrency, floor_ms, 1000.0 + idx)
        for concurrency, floors in regular_floors.items()
        for idx, floor_ms in enumerate(floors)
    ]
    records += [
        _decode_pool(4, 3.5, 10.0),
        _decode_pool(4, 3.5, 5000.0),
        _decode_pool(4, 1.0, 9000.0, slo_met=False),
        _decode_pool(4, None, 9000.0),
    ]
    payload["decode_pools"] = records

    html_text = render_html(payload)
    assert f"Decode Pools ({2 * kept} of {len(records)})</button>" in html_text
    embedded = _list_dicts(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["decode_pools"]
    )
    at_c4 = [(row["bt"], row["et"]) for row in embedded if row["c"] == _POOL_CONC_HIGH]
    c4_prefix = [(1.0, 9000.0), (3.5, 5000.0), (3.5, 10.0)]
    assert at_c4[: len(c4_prefix)] == c4_prefix
    assert [floor for floor, _ in at_c4[len(c4_prefix) :]] == sorted(regular_floors[4])[
        : kept - len(c4_prefix)
    ]
    assert [
        row["bt"] for row in embedded if row["c"] == _EXPECTED_CONCURRENCY_DUPLICATES
    ] == sorted(regular_floors[2])[:kept]

    static_body = _tbody(html_text, "decode-pools-tbody")
    assert static_body.count("<code>c=4</code>") == kept
    assert "<code>c=2</code>" not in static_body


def test_first_paint_selects_the_layout_the_script_selects(
    sample_payload: SolvePayload,
) -> None:
    """Meta lines, highlighted row, and highlighted point show the first row."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 2)
    first, second = _list_dicts(payload["candidates"])
    first["bound_tpot_ms"], first["output_throughput_per_chip"] = 0.2001, 100.0
    second["bound_tpot_ms"], second["output_throughput_per_chip"] = 0.2004, 200.0
    _dict_val(first["decode_floor"])["hard_floor_ms"] = 0.333
    _dict_val(second["decode_floor"])["hard_floor_ms"] = 0.111
    html_text = render_html(payload)
    explorer = _dict_val(_embedded_report_payload(html_text)["explorer"])
    rows = _list_dicts(explorer["rows"])
    expected_distinct_rows = 2
    assert len({row["dm"] for row in rows}) == expected_distinct_rows
    selected = rows[_int_val(explorer["default_selected_idx"])]
    expected_selected_et = 200.0
    assert selected["et"] == expected_selected_et
    label = html_lib.escape(f"Selected: {selected['dm']} (c=64)")
    assert html_text.count(f">{label}</p>") == expected_distinct_rows
    selected_row = re.search(
        r'<tr data-row-idx="\d+" class="row-selected">(.*?)</tr>',
        _tbody(html_text, "explorer-tbody"),
        re.DOTALL,
    )
    assert selected_row is not None
    assert f">{html_lib.escape(str(selected['dm']))}<" in selected_row.group(1)
    highlighted = re.findall(
        r'<circle [^>]*r="6.5"[^>]*><title>([^<]*)</title>', html_text
    )
    assert len(highlighted) == 1
    assert html_lib.unescape(highlighted[0]).startswith(f"{selected['dm']} | c=64 | ")
    limits_chart = _section(html_text, "limits-chart")
    expected_hard_floor = 0.111
    df_vec = selected["df"]
    assert isinstance(df_vec, list)
    assert df_vec[_DF_HARD_FLOOR_IDX] == expected_hard_floor
    assert f"Hard Floor: {expected_hard_floor} ms" in limits_chart
    assert "TPOT Bound = Hard Floor.</p>" in limits_chart
    assert "0.333 ms" not in limits_chart


def test_reference_card_and_step_note_state_how_numbers_are_defined(
    sample_payload: SolvePayload,
) -> None:
    """The card gives the rank among layouts; the step note ties floor to bound."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets"] * 2)
    cands = _list_dicts(payload["candidates"])
    payload["scenario"] = {**dict(sample_payload["scenario"]), "accept_len": 2.0}
    payload["reference"] = {
        "found": True,
        "point": cands[1],
        "rank_by_tpot_bound": 1327,
        "candidates": 1734,
        "concurrency": 64,
    }
    html_text = render_html(payload)
    assert (
        "TPOT bound rank 1,327 of 1,734 layouts at c=64 (ties share a rank)"
        in html_text
    )
    assert "TPOT Bound = Hard Floor / 2 accepted tokens per step.</p>" in html_text
    assert "<th>Row</th>" in html_text
    assert "rows after the first 15 are not ranks" in html_text

    payload["reference"] = {"found": True, "point": cands[1]}
    assert "Survived (L1 legal)" in render_html(payload)


def test_html_report_calls_out_tpu_serving_bound_hf_diffs(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify HTML subtitle and Assumptions card call out TPU serving-bound HF diffs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    default_html_path = tmp_path / "default_bound.html"
    base_argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(cfg_path),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "8",
    ]
    assert cli.main([*base_argv, "--html", str(default_html_path)]) == 0
    capsys.readouterr()
    default_html = default_html_path.read_text(encoding="utf-8")
    header_match = re.search(r"<header>(.*?)</header>", default_html, re.DOTALL)
    assert header_match is not None
    header_text = html_lib.unescape(header_match.group(1))
    assert "(tpu_serving_bound; HF: " in header_text
    assert "kv_dtype=bfloat16 (unset)->fp8" in header_text
    assert "state_dtype=float32 (mamba_ssm_dtype)->bf16" in header_text

    assumptions_sec = _section(default_html, "assumptions-card")
    assert "<strong>TPU Theoretical Bound vs. HF Config:</strong>" in assumptions_sec
    assumptions_text = html_lib.unescape(re.sub(r"<[^>]+>", "", assumptions_sec))
    assert "kv_dtype: HF bfloat16 (unset)" in assumptions_text
    assert "effective fp8 [tpu_serving_bound]" in assumptions_text
    assert "state_dtype: HF float32 (mamba_ssm_dtype)" in assumptions_text
    assert "effective bf16 [tpu_serving_bound]" in assumptions_text

    restored_html_path = tmp_path / "restored_hf.html"
    assert (
        cli.main(
            [
                *base_argv,
                "--kv-dtype",
                "bf16",
                "--state-dtype",
                "fp32",
                "--html",
                str(restored_html_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    restored_html = restored_html_path.read_text(encoding="utf-8")
    assert "(tpu_serving_bound; HF:" not in restored_html
    assert "TPU Theoretical Bound vs. HF Config:" not in restored_html
    assert "kv=bf16 (2B, flag)" in restored_html
    assert "state=float32 (4B, flag)" in restored_html


def test_select_explorer_points_retains_pareto_past_cap(
    sample_payload: SolvePayload,
) -> None:
    """Retain Pareto points ranked past the 80-row cap before bound-order fill."""
    total_points = 100
    pareto_tail_idx = 95
    expected_max_rows = 80
    base = copy.deepcopy(dict(sample_payload["frontier"][0]))
    group: list[dict[str, object]] = []
    for idx in range(total_points):
        point = copy.deepcopy(base)
        point["concurrency"] = 64
        point["slo_verdict"] = "estimate_meets"
        point["is_pareto"] = idx == pareto_tail_idx
        _dict_val(point["decode_pool"])["kv_split"] = idx + 1
        _dict_val(point["decode_pool"])["hbm_used_gb"] = 40.0 + idx * 0.1
        point["bound_tpot_ms"] = 0.2 + idx * 0.01
        point["floor_output_throughput_per_chip"] = 5000.0 - idx * 10.0
        point["output_throughput_per_chip"] = 1000.0 - idx * 5.0
        point["est_interactivity_tok_s"] = 100.0 - idx * 0.5
        group.append(point)

    selected = _select_explorer_points(group, ref_key=None, accept_len=1.0)
    assert len(selected) == expected_max_rows
    retained_kv_splits = [
        _int_val(_dict_val(point["decode_pool"])["kv_split"]) for point in selected
    ]
    assert (pareto_tail_idx + 1) in retained_kv_splits
    assert retained_kv_splits[-1] == pareto_tail_idx + 1


@pytest.mark.parametrize("mode", ["est", "bound"])
def test_tradeoff_svg_and_view_note_support_est_and_bound_modes(mode: str) -> None:
    """Trade-off SVG and view note handle est and bound axes, callouts, and overlap."""
    assert _tradeoff_view_note([], conc="all", mode=mode) == (
        "Current view (All concurrencies): 0 layouts."
    )
    rows: list[dict[str, object]] = [
        {
            "dm": "TP8",
            "pm": "",
            "c": 64,
            "v": "estimate_meets",
            "bt": 2.0,
            "fc": 2000.0,
            "ei": 200.0,
            "et": 2000.0,
            "ref": False,
        },
        {
            "dm": "TP4 x DP2",
            "pm": "",
            "c": 64,
            "v": "estimate_meets",
            "bt": 2.0,
            "fc": None,
            "ei": 200.0,
            "et": 2000.0,
            "ref": False,
        },
        {
            "dm": "TP2 x DP4",
            "pm": "",
            "c": 64,
            "v": "estimate_meets",
            "bt": 1.0,
            "fc": 1200.0,
            "ei": 300.0,
            "et": 1500.0,
            "ref": False,
        },
        {
            "dm": "TP4 x DCP2",
            "pm": "",
            "c": 64,
            "v": "estimate_meets",
            "bt": 1.5,
            "fc": 1600.0,
            "ei": 250.0,
            "et": 1800.0,
            "ref": True,
        },
    ]
    overlap_note = _tradeoff_view_note(rows, conc=64, mode=mode)
    svg = _render_tradeoff_svg(
        list(enumerate(rows)),
        selected_idx=0,
        mode=mode,
        has_slo=True,
    )
    if mode == "bound":
        assert overlap_note == "Current view (c=64): 3 embedded layouts."
        assert "TP4 x DP2" not in svg
        assert "Max Bound Interactivity (1000 / bound_tpot_ms, tok/s)" in svg
        assert "Physical Output Throughput Ceiling (tok/s/chip)" in svg
        assert 'stroke="#0284c7"' in svg
        assert ">Min Bound TPOT<" in svg
        assert ">Max Output Ceiling<" in svg
        assert ">Reference<" in svg
        dup_bound_rows = [rows[0], {**rows[1], "fc": 2000.0}, rows[2], rows[3]]
        assert (
            "Current view (c=64): 4 embedded layouts (3 distinct plot positions;"
            in _tradeoff_view_note(dup_bound_rows, conc=64, mode="bound")
        )
        missing_only_svg = _render_tradeoff_svg(
            list(enumerate([rows[1]])),
            selected_idx=0,
            mode="bound",
            has_slo=True,
        )
        assert "Bound ceiling unavailable" in missing_only_svg
        assert "2000.0" not in missing_only_svg
    else:
        assert (
            "Current view (c=64): 4 embedded layouts (3 distinct plot positions;"
            in (overlap_note)
        )
        assert "Est. Interactivity (tok/s)" in svg
        assert "Est. Output Throughput per Chip (tok/s/chip)" in svg
        assert 'stroke="#2563eb"' in svg
        assert ">Max Est. Output<" in svg
        assert ">Reference<" in svg


def test_decode_pool_multi_concurrency_not_stamped_ruled_out(
    disagg_payload: SolvePayload,
) -> None:
    """Multi-concurrency decode pools must emit undecided rather than ruled_out."""
    payload: dict[str, object] = copy.deepcopy(dict(disagg_payload))
    payload["scenario"] = {**dict(disagg_payload["scenario"]), "tpot_slo_ms": 5.0}
    template = copy.deepcopy(dict(disagg_payload["decode_pools"][0]))
    c1_ruled = {
        **template,
        "concurrency": 1,
        "tpot_floor_ms": 10.0,
        "slo_met": False,
    }
    c4_undecided = {
        **template,
        "concurrency": 4,
        "tpot_floor_ms": 10.0,
        "slo_met": False,
    }
    c4_meets = {
        **template,
        "concurrency": 4,
        "tpot_floor_ms": 2.0,
        "slo_met": True,
    }
    payload["decode_pools"] = [c1_ruled, c4_undecided, c4_meets]
    html_text = render_html(payload)
    embedded_dec = _list_dicts(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["decode_pools"]
    )
    verdicts_by_c = [(row["c"], row["v"]) for row in embedded_dec]
    assert (1, SLO_VERDICT_RULED_OUT) in verdicts_by_c
    assert (4, "undecided") in verdicts_by_c
    assert (4, "estimate_meets") in verdicts_by_c
    assert (4, SLO_VERDICT_RULED_OUT) not in verdicts_by_c


def test_pools_only_disagg_shows_no_hbm_oom_or_infeasible_badge() -> None:
    """Pools-only disagg without --pairs must not emit false HBM OOM banners."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="pools-only-check",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1, 4),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(include_pairs=False, max_chips=4, compute_crossovers=False),
    )
    payload = build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
    )
    html_text = render_html(payload)
    env_sec = _section(html_text, "physical-envelope")
    assert "INFEASIBLE" not in env_sec
    assert "POOLS ONLY" in env_sec
    assert "HBM memory constraints" not in html_text


def test_disagg_explorer_displays_decode_and_prefill_prefix_hit_rates(
    disagg_payload: SolvePayload,
) -> None:
    """Disagg explorer distinguishes decode vs prefill effective prefix hit rates."""
    payload: dict[str, object] = copy.deepcopy(dict(disagg_payload))
    cand = copy.deepcopy(dict(disagg_payload["candidates"][0]))
    cand["kv_cache_capacity_tokens"] = 16000
    cand["decode_effective_prefix_hit_rate"] = 0.25
    cand["effective_prefix_hit_rate"] = 0.80
    payload["candidates"] = [cand]
    payload["frontier"] = [cand]
    payload["top_k"] = [cand]
    payload["concurrency_top_k"] = {}
    payload["bound_families_by_concurrency"] = {}
    payload["recommended"] = cand
    html_text = render_html(payload)
    row = _list_dicts(
        _dict_val(_embedded_report_payload(html_text)["explorer"])["rows"]
    )[0]
    assert row["kv"] == "16k / D:25% · P:80%"
    disagg_kv_col = _COL_KV_HIT + 1
    cells = _table_cells(_tbody(html_text, "explorer-tbody"))[0]
    assert cells[disagg_kv_col] == "16k / D:25% · P:80%"


@pytest.mark.parametrize("reserve_gb", [8.0, 16.0])
def test_html_assumptions_renders_hbm_reserve_gb_not_utilization_when_reserve_supplied(
    reserve_gb: float,
) -> None:
    """Verify HTML renders HBM reserve instead of utilization when reserve is set."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="reserve-check",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=5000.0,
        tpot_slo_ms=100.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        mixed_opts(max_chips=4, hbm_reserve_gb=reserve_gb, compute_crossovers=False),
    )
    payload = build_solve_payload(plan, chip=chip, model="qwen3_5")
    provenance = _dict_val(payload["provenance"])
    assert "hbm_utilization" not in provenance
    supplied_flags = {
        entry["flag"] for entry in _list_dicts(provenance["supplied_values"])
    }
    assert "--hbm-reserve-gb" in supplied_flags
    assert "--hbm-utilization" not in supplied_flags
    assumption_names = {
        row["name"] for row in _list_dicts(payload["solver_assumptions"])
    }
    assert "hbm_utilization" not in assumption_names
    html_text = render_html(payload)
    assert f"minus <code>{reserve_gb:.2f} GB</code> HBM reserve" in html_text
    assert "HBM utilization" not in html_text


def test_report_renders_unidir_ici_dense_pool_chip_and_output_qps_headlines(
    sample_payload: SolvePayload,
) -> None:
    """HTML uses unidir ICI, dense pool_label(chip), output tok/s, and QPS."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    cand = copy.deepcopy(dict(sample_payload["candidates"][0]))
    cand["floor_output_throughput_per_chip"] = 400.0
    cand["floor_output_throughput_per_slice"] = 1600.0
    cand["floor_request_rate_qps"] = 6.25
    cand["output_throughput_per_chip"] = 300.0
    cand["output_throughput_per_slice"] = 1200.0
    cand["request_rate_qps"] = 4.6875
    payload["candidates"] = [cand]
    payload["frontier"] = [cand]
    payload["top_k"] = [cand]
    payload.pop("layer1_envelope", None)
    payload["concurrency_top_k"] = {}
    payload["bound_families_by_concurrency"] = {}
    payload["recommended"] = cand
    payload["has_moe"] = False
    html_text = render_html(payload)
    assert "unidir ICI" in html_text
    assert "bidir ICI" not in html_text
    env_sec = _section(html_text, "physical-envelope")
    assert "Max Output Ceiling [bound]" in env_sec
    assert "out tok/s/chip" in env_sec
    assert "1,600.0 /slice" in env_sec
    assert "6.250 req/s" in env_sec
    assert "<th>Output Ceiling (tok/s/chip) [bound]</th>" in html_text
    assert "<th>Est. Output (tok/s/chip) [est]</th>" in html_text
    assert "<th>Est. QPS (req/s) [est]</th>" in html_text
    assert "<th>Est. Output (tok/s/chip | /slice) [est]</th>" in html_text
    assert "<th>Est. QPS (req/s/inst) [est]</th>" in html_text
    cells = _table_cells(_tbody(html_text, "explorer-tbody"))[0]
    assert cells[_COL_EST_TPUT] == "300.0 1,200.0 /slice"
    assert cells[_COL_EST_QPS] == "4.688"
    custom_chip = dc_replace(CHIPS["tpu7x"], chips_per_host=2, cores_per_chip=4)
    dense_lbl = _pool_inline_label(
        _dict_val(cand["decode_pool"]), has_moe=False, chip=custom_chip
    )
    assert "2 hosts" in dense_lbl
    assert "16 cores" in dense_lbl


def test_report_renders_crossover_banner_when_populated(
    sample_payload: SolvePayload,
) -> None:
    """Envelope card renders Prefix-Hit Regime stat box only when range is populated."""
    absent_payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    absent_payload["winner_prefix_hit_range"] = None
    absent_payload["prefix_hit_crossover_rate"] = None
    assert "Prefix-Hit Regime [est]" not in _section(
        render_html(absent_payload), "physical-envelope"
    )
    for hit_range, rate, expected_tag in (
        ([0.25, 0.9], 0.6, "(crossover=0.60)"),
        ([0.0, 1.0], None, "(stable)"),
    ):
        payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
        payload["winner_prefix_hit_range"] = hit_range
        payload["prefix_hit_crossover_rate"] = rate
        env = _section(render_html(payload), "physical-envelope")
        assert "Prefix-Hit Regime [est]" in env
        assert f"[{hit_range[0]:.2f}, {hit_range[1]:.2f}]" in env
        assert expected_tag in env


def test_report_escapes_html_comment_script_breakout_and_parses_json(
    sample_payload: SolvePayload,
) -> None:
    """Embedded JSON escapes < as \u003c so HTML comments cannot break <script>."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    injected = "<!--<script </script>alert(1)</script>"
    payload["model"] = injected
    html_text = render_html(payload)
    _, json_section = html_text.split('<script type="application/json"', 1)
    json_blob = json_section.split(">", 1)[1].split("</script>", 1)[0]
    assert "<" not in json_blob
    parsed = json.loads(json_blob)
    assert parsed["model"] == injected


def test_report_header_shows_max_instances_and_pins_without_chip_budget(
    sample_payload: SolvePayload,
) -> None:
    """Header renders Max Instances and Pins even when chip budget is zero."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    payload["budget"] = 0
    payload["budget_source"] = "max_instances"
    payload["max_instances"] = 4
    payload["chip_budget"] = {
        "max_chips": None,
        "budget_source": "max_instances",
        "max_instances": 4,
        "pins": {"prefill_topology": "2x2x1", "decode_topology": "2x2x1"},
    }
    html_text = render_html(payload)
    assert "Max Instances: 4 (max_instances)" in html_text
    assert "[Pins: P-slice: 2x2x1, D-slice: 2x2x1]" in html_text
    assert "Search Budget:" not in html_text

    pins_only: dict[str, object] = copy.deepcopy(payload)
    pins_only["max_instances"] = None
    pins_only["chip_budget"] = {
        "max_chips": None,
        "budget_source": "pins",
        "max_instances": None,
        "pins": {"prefill_topology": "2x2x1"},
    }
    pins_html = render_html(pins_only)
    assert "[Pins: P-slice: 2x2x1]" in pins_html


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json"])
def test_disagg_pairs_budget_failure_renders_infeasible_not_pools_only_or_hbm_oom(
    fixture_name: str,
) -> None:
    """Budget-rejected --pairs solve renders INFEASIBLE, never POOLS ONLY or HBM OOM."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="disagg-budget-failure",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1, 4),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(include_pairs=True, max_chips=4, compute_crossovers=False),
    )
    payload = build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
    )
    assert any(
        str(w).startswith("NO_DISAGG_PAIR_FITS_BUDGET")
        for w in payload.get("warnings", ())
    )
    html_text = render_html(payload)
    env_sec = _section(html_text, "physical-envelope")
    assert "INFEASIBLE" in env_sec
    assert "POOLS ONLY" not in env_sec
    assert "HBM memory constraints" not in html_text
    assert "chip/instance budget" in html_text

    zero_enum: dict[str, object] = copy.deepcopy(dict(payload))
    zero_enum["prefill_pools"] = []
    zero_enum["decode_pools"] = []
    zero_enum["warnings"] = []
    zero_enum["search"] = {
        "enumerated": 0,
        "hbm_fit": 0,
        "slo_met": 0,
        "frontier": 0,
        "pairs_evaluated": True,
    }
    zero_html = render_html(zero_enum)
    assert "HBM memory constraints" not in zero_html
    assert "No candidate layout fit within the chip/instance budget" in zero_html


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json"])
def test_pools_only_disagg_renders_concurrency_pills_active_pool_tab_and_card2_stats(
    fixture_name: str,
) -> None:
    """Pools-only disagg populates concurrency pills, active pool tab, and Card 2."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="pools-only-ui",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1, 4),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(include_pairs=False, max_chips=4, compute_crossovers=False),
    )
    payload = build_solve_payload(
        plan,
        chip=chip,
        dtypes=bundle.dtypes,
        model=bundle.identity.hf_repo,
    )
    html_text = render_html(payload)
    embedded = _embedded_report_payload(html_text)
    explorer = _dict_val(embedded["explorer"])
    assert explorer["default_conc"] == _POOL_CONC_HIGH
    assert explorer["default_tab"] == "decode"
    assert 'data-conc-btn="1"' in html_text
    assert 'class="pill-btn active" data-conc-btn="4"' in html_text
    assert 'class="pill-btn active" data-tab-btn="decode"' in html_text
    assert 'class="pill-btn active" data-tab-btn="candidates"' not in html_text
    assert '<div id="panel-candidates" class="hidden-panel table-wrap">' in html_text
    assert '<div id="panel-decode" class="table-wrap">' in html_text
    assert "ex.default_tab" in html_text

    env_sec = _section(html_text, "physical-envelope")
    tpot_match = re.search(
        r"Min Bound TPOT \[bound\]</div>\s*<div class=\"stat-value\">([^<]+)",
        env_sec,
    )
    hbm_match = re.search(
        r"Min HBM Footprint \[bound\]</div>\s*<div class=\"stat-value\">([^<]+)",
        env_sec,
    )
    assert tpot_match is not None
    assert tpot_match.group(1).strip() != "-"
    assert hbm_match is not None
    assert "N/A" not in hbm_match.group(1)

    prefill_only: dict[str, object] = copy.deepcopy(dict(payload))
    prefill_only["decode_pools"] = []
    prefill_html = render_html(prefill_only)
    assert (
        _dict_val(_embedded_report_payload(prefill_html)["explorer"])["default_tab"]
        == "prefill"
    )
    assert 'class="pill-btn active" data-tab-btn="prefill"' in prefill_html
    assert '<div id="panel-prefill" class="table-wrap">' in prefill_html


def test_explorer_filter_searches_slice_topology_and_chip_count(
    sample_html: str,
) -> None:
    """Client-side explorer filter indexes slice topology subtitles and chip count."""
    fn_match = re.search(
        r"function activeRows\(\).*?var hay\s*=([^;]+);", sample_html, re.DOTALL
    )
    assert fn_match is not None
    hay_expr = fn_match.group(1)
    assert "r.ps" in hay_expr
    assert "r.ds" in hay_expr
    assert "r.ch" in hay_expr


def test_render_html_handles_infinite_ici_bw_chip_spec(
    sample_payload: SolvePayload,
) -> None:
    """Embedded JSON maps ChipSpec(ici_bw=inf) to None with strict NaN checks."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    chip_spec = dict(_dict_val(payload["chip_spec"]))
    chip_spec["ici_bw"] = math.inf
    payload["chip_spec"] = chip_spec
    html_text = render_html(payload)
    embedded = _embedded_report_payload(html_text)
    assert _dict_val(embedded["chip_spec"])["ici_bw"] is None

    bad_payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    bad_rec = copy.deepcopy(_dict_val(bad_payload["recommended"]))
    bad_rec["est_ttft_ms"] = math.inf
    bad_payload["recommended"] = bad_rec
    with pytest.raises(ValueError, match="JSON compliant"):
        render_html(bad_payload)


def test_ruled_out_reference_layout_surfaces_slo_rejection_in_card2(
    sample_payload: SolvePayload,
) -> None:
    """Found but ruled-out reference layouts display rejection context in Card 2."""
    payload = _payload_with_verdicts(sample_payload, ["estimate_meets", "ruled_out"])
    cands = _list_dicts(payload["candidates"])
    payload["reference"] = {
        "layout": "2x2x1 TP4",
        "found": True,
        "ruled_out": True,
        "rejected_by": "TPOT lower bound exceeds SLO",
        "concurrency": 64,
        "candidates": 4,
        "rank_by_tpot_bound": 3,
        "point": cands[1],
    }
    html_text = render_html(payload)
    env_sec = _section(html_text, "physical-envelope")
    assert "Ruled out" in env_sec
    assert "TPOT lower bound exceeds SLO" in env_sec
    assert "Survived (L1 legal)" not in env_sec
    assert "ruled out by SLO" in html_text

    minimal_ref: dict[str, object] = copy.deepcopy(payload)
    minimal_ref["reference"] = {
        "layout": "2x2x1 TP4",
        "found": True,
        "ruled_out": True,
        "point": cands[1],
    }
    minimal_env = _section(render_html(minimal_ref), "physical-envelope")
    assert "Ruled out" in minimal_env
    assert "Survived (L1 legal)" not in minimal_env


def test_compact_bound_families_retains_recommended_family_beyond_cap(
    sample_payload: SolvePayload,
) -> None:
    """Compact bound families retain recommended and reference families past 40 rows."""
    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    cands = [dict(cand) for cand in list(sample_payload["candidates"])]
    rec = copy.deepcopy(cands[0])
    rec["concurrency"] = 128
    _dict_val(rec["decode_pool"])["tp"] = 8
    _dict_val(rec["decode_pool"])["dp"] = 43
    ref_pt = copy.deepcopy(cands[0])
    ref_pt["concurrency"] = 128
    _dict_val(ref_pt["decode_pool"])["tp"] = 8
    _dict_val(ref_pt["decode_pool"])["dp"] = 45

    entries: list[dict[str, object]] = []
    for idx in range(1, 46):
        member = copy.deepcopy(cands[0])
        member["concurrency"] = 128
        _dict_val(member["decode_pool"])["tp"] = 8
        _dict_val(member["decode_pool"])["dp"] = idx
        entry = _make_family_entry(
            [member],
            rank=idx,
            family=("mixed", "2x2x1", f"TP8 x DP{idx}"),
        )
        entries.append(entry)

    payload["recommended"] = rec
    payload["reference"] = {"found": True, "point": ref_pt}
    payload["bound_families_by_concurrency"] = {"128": entries}
    html_text = render_html(payload)
    embedded = _embedded_report_payload(html_text)
    families = _list_dicts(_dict_val(embedded["bound_families_by_concurrency"])["128"])
    ranks = {_int_val(item["rank"]) for item in families}
    assert {43, 45} <= ranks


def _make_pools_only_base(disagg_payload: SolvePayload) -> dict[str, object]:
    """Return a clean pools-only disagg payload with both prefill and decode pools."""
    payload: dict[str, object] = copy.deepcopy(dict(disagg_payload))
    payload["candidates"] = []
    payload["frontier"] = []
    payload["top_k"] = []
    payload["concurrency_top_k"] = {}
    payload["bound_families_by_concurrency"] = {}
    payload["recommended"] = None
    payload["search"] = {
        "enumerated": 4,
        "hbm_fit": 2,
        "slo_met": 1,
        "frontier": 0,
        "core_grid": 4,
        "pairs_evaluated": False,
    }
    pref = copy.deepcopy(_dict_val(next(iter(disagg_payload["prefill_pools"]))))
    dec = copy.deepcopy(_dict_val(next(iter(disagg_payload["decode_pools"]))))
    pref["concurrency"] = 1
    pref["slo_met"] = True
    pref["ttft_floor_ms"] = 12.0
    dec["concurrency"] = 1
    dec["slo_met"] = True
    dec["tpot_floor_ms"] = 2.0
    payload["prefill_pools"] = [pref]
    payload["decode_pools"] = [dec]
    return payload


def test_pools_only_retains_undecided_pools_for_envelope_bounds(
    disagg_payload: SolvePayload,
) -> None:
    """Retain UNDECIDED pools in pools-only Card 2 instead of marking ruled out."""
    payload = _make_pools_only_base(disagg_payload)
    scenario = _dict_val(payload["scenario"])
    scenario["tpot_slo_ms"] = 10.0

    dec_undecided = copy.deepcopy(_list_dicts(payload["decode_pools"])[0])
    dec_undecided["slo_met"] = False
    dec_undecided["tpot_floor_ms"] = 1.5
    dec_undecided["tpot_ms"] = 18.0
    dec_undecided["pool"] = {**_dict_val(dec_undecided["pool"]), "hbm_used_gb": 12.3}

    dec_ruled_out = copy.deepcopy(dec_undecided)
    dec_ruled_out["tpot_floor_ms"] = 25.0
    dec_ruled_out["tpot_ms"] = 40.0
    dec_ruled_out["pool"] = {**_dict_val(dec_ruled_out["pool"]), "hbm_used_gb": 9.9}

    payload["decode_pools"] = [dec_undecided, dec_ruled_out]
    html_text = render_html(payload)
    env_sec = _section(html_text, "physical-envelope")
    assert "INFEASIBLE" not in env_sec
    assert "POOLS ONLY" in env_sec
    assert "1.500" in env_sec
    assert "25.000" not in env_sec
    assert "12.3 /" in env_sec
    assert "9.9 /" not in env_sec


def test_pools_only_zero_survivors_in_either_role_marks_infeasible(
    disagg_payload: SolvePayload,
) -> None:
    """Mark pools-only INFEASIBLE without fallback when a role has zero survivors."""
    dec_zero = _make_pools_only_base(disagg_payload)
    _dict_val(dec_zero["scenario"])["tpot_slo_ms"] = 5.0
    dec_ruled = _list_dicts(dec_zero["decode_pools"])[0]
    dec_ruled["slo_met"] = False
    dec_ruled["concurrency"] = 1
    dec_ruled["tpot_floor_ms"] = 25.0

    dec_html = render_html(dec_zero)
    dec_env = _section(dec_html, "physical-envelope")
    assert "INFEASIBLE" in dec_env
    assert "POOLS ONLY" not in dec_env
    assert "25.000" not in dec_env
    assert "N/A" in dec_env

    pref_zero = _make_pools_only_base(disagg_payload)
    _dict_val(pref_zero["scenario"])["ttft_slo_ms"] = 5.0
    pref_ruled = _list_dicts(pref_zero["prefill_pools"])[0]
    pref_ruled["slo_met"] = False
    pref_ruled["ttft_floor_ms"] = 50.0
    _list_dicts(pref_zero["decode_pools"])[0]["tpot_floor_ms"] = 2.0

    pref_html = render_html(pref_zero)
    pref_env = _section(pref_html, "physical-envelope")
    assert "INFEASIBLE" in pref_env
    assert "POOLS ONLY" not in pref_env
    assert "2.000" not in pref_env
    assert "N/A" in pref_env


def test_report_scalars_reject_non_finite_floats() -> None:
    """_as_float and _as_int reject NaN and Inf instead of propagating or raising."""
    for bad in (math.nan, math.inf, -math.inf):
        assert _as_float(bad, _FALLBACK_FLOAT) == _FALLBACK_FLOAT
        assert _as_int(bad, _FALLBACK_INT) == _FALLBACK_INT


def test_hbm_utilization_uses_consistent_usable_limit_across_cards(
    sample_payload: SolvePayload,
) -> None:
    """Keep hbm_utilization consistent across Card 2, specs, and assumptions."""
    chip = CHIPS["tpu7x"]
    expected_usable = chip.hbm_bytes / _GIGA_BYTES * _TEST_HBM_UTILIZATION

    synthetic: dict[str, object] = copy.deepcopy(dict(sample_payload))
    synthetic["hbm_reserve_gb"] = 0.0
    synthetic["hbm_utilization"] = _TEST_HBM_UTILIZATION
    synthetic["provenance"] = {
        "calibrated": False,
        "basis": "Analytical bounds",
        "hf_config_diffs": [],
    }
    assert _derive_default_hbm_limit_gb(synthetic) == pytest.approx(expected_usable)
    syn_html = render_html(synthetic)
    assert f"/ {expected_usable:.1f}" in _section(syn_html, "physical-envelope")
    assert f"{expected_usable:.2f} GB" in syn_html
    assert "HBM Utilization Cap:" in syn_html
    assert "HBM Workspace Reserve:" not in syn_html

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    util_scenario = TrafficScenario(
        name="hbm-util-check",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    solved_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        util_scenario,
        mixed_opts(
            max_chips=4, hbm_utilization=_TEST_HBM_UTILIZATION, compute_crossovers=False
        ),
    )
    solved_payload = build_solve_payload(solved_plan, chip=chip, dtypes=bundle.dtypes)
    solved_html = render_html(solved_payload)
    assert f"/ {expected_usable:.1f}" in _section(solved_html, "physical-envelope")
    assert f"{expected_usable:.2f} GB" in solved_html
    assert "HBM Utilization Cap:" in solved_html
    assert "HBM Workspace Reserve:" not in solved_html


def test_empty_table_messages_shared_between_static_html_and_js(
    sample_payload: SolvePayload,
) -> None:
    """Static SSR and JS template share identical empty-table placeholder strings."""
    empty_payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    empty_payload["candidates"] = []
    empty_payload["frontier"] = []
    empty_payload["top_k"] = []
    empty_payload["concurrency_top_k"] = {}
    empty_payload["recommended"] = None
    empty_payload["reference"] = None
    empty_payload["bound_families_by_concurrency"] = {}
    html_text = render_html(empty_payload)
    assert _EMPTY_EXPLORER_TABLE_TEXT in _tbody(html_text, "explorer-tbody")
    assert _EMPTY_EXPLORER_TABLE_TEXT in JS_INTERACTIVE
    assert _EMPTY_POOL_TABLE_TEXT in JS_INTERACTIVE
    assert _EMPTY_FAMILY_TABLE_TEXT in JS_INTERACTIVE
    assert "__EMPTY_EXPLORER_TABLE_TEXT__" not in html_text
    assert "__EMPTY_POOL_TABLE_TEXT__" not in html_text
    assert "__EMPTY_FAMILY_TABLE_TEXT__" not in html_text


def test_point_floor_output_tput_never_falls_back_to_estimate(
    sample_payload: SolvePayload,
) -> None:
    """Output ceiling extraction returns None when missing rather than [est]."""
    assert _point_floor_output_tput({"output_throughput_per_chip": 500.0}) is None
    assert (
        _point_floor_output_tput(
            {
                "floor_output_throughput_per_chip": None,
                "output_throughput_per_chip": 500.0,
            }
        )
        is None
    )
    assert (
        _point_floor_output_tput(
            {
                "floor_output_throughput_per_chip": 0.0,
                "output_throughput_per_chip": 500.0,
            }
        )
        is None
    )
    assert _point_floor_output_tput(
        {
            "floor_output_throughput_per_chip": 750.0,
            "output_throughput_per_chip": 500.0,
        }
    ) == pytest.approx(750.0)

    payload: dict[str, object] = copy.deepcopy(dict(sample_payload))
    cand = copy.deepcopy(dict(sample_payload["candidates"][0]))
    cand["floor_output_throughput_per_chip"] = None
    cand["floor_output_throughput_per_slice"] = None
    cand["floor_request_rate_qps"] = None
    cand["output_throughput_per_chip"] = 500.0
    payload["candidates"] = [cand]
    payload["frontier"] = [cand]
    payload["top_k"] = [cand]
    payload["concurrency_top_k"] = {}
    payload["ruled_out_candidates"] = []
    payload["recommended"] = cand
    html_text = render_html(payload)
    env_sec = _section(html_text, "physical-envelope")
    assert "Max Output Ceiling [bound]" in env_sec
    assert "500.0" not in env_sec

    embedded = _embedded_report_payload(html_text)
    compact_rows = _list_dicts(_dict_val(embedded["explorer"])["rows"])
    expected_est_tput = 500.0
    missing_fc_row = next(
        row
        for row in compact_rows
        if row.get("fc") is None and row.get("et") == expected_est_tput
    )
    bound_svg = _render_tradeoff_svg(
        [(0, missing_fc_row)],
        selected_idx=0,
        mode="bound",
        has_slo=True,
    )
    assert "Bound ceiling unavailable" in bound_svg
    assert "500.0" not in bound_svg


def test_pool_not_ruled_out_stats_match_html_verdicts_at_multi_concurrency() -> None:
    """Pools-only SearchStats.not_ruled_out matches HTML pool verdicts at c > 1."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    high_conc = 16
    scenario = TrafficScenario(
        name="pool-verdict-parity",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1, high_conc),
        kv_working_set_turns=1.0,
        ttft_slo_ms=60_000.0,
        tpot_slo_ms=0.65,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        disagg_opts(topo, include_pairs=False, compute_crossovers=False),
    )
    assert plan.search is not None
    all_records = (*plan.prefill_pools, *plan.decode_pools)
    rec_verdicts = [
        pool_record_verdict(
            PoolVerdictQuery(
                role=rec.role,
                concurrency=rec.concurrency,
                slo_met=rec.slo_met,
                ttft_floor_ms=rec.ttft_floor_ms,
                tpot_floor_ms=rec.tpot_floor_ms,
                ttft_slo_ms=scenario.ttft_slo_ms,
                tpot_slo_ms=scenario.tpot_slo_ms,
                osl=scenario.osl,
            )
        )
        for rec in all_records
    ]
    expected_not_ruled_out = sum(
        1 for verdict in rec_verdicts if verdict != SLO_VERDICT_RULED_OUT
    )
    assert plan.search.not_ruled_out == expected_not_ruled_out
    assert plan.search.envelope_feasible == expected_not_ruled_out

    dec_c1 = [
        verdict
        for rec, verdict in zip(all_records, rec_verdicts, strict=True)
        if rec.role == "decode" and rec.concurrency == 1
    ]
    dec_c_high = [
        verdict
        for rec, verdict in zip(all_records, rec_verdicts, strict=True)
        if rec.role == "decode" and rec.concurrency == high_conc
    ]
    assert SLO_VERDICT_RULED_OUT in dec_c1
    assert SLO_VERDICT_UNDECIDED in dec_c_high
    assert SLO_VERDICT_RULED_OUT not in dec_c_high

    html_text = render_html(build_solve_payload(plan, chip=chip))
    explorer = _dict_val(_embedded_report_payload(html_text)["explorer"])
    html_dec_verdicts = [
        (row["c"], row["v"]) for row in _list_dicts(explorer["decode_pools"])
    ]
    assert (1, SLO_VERDICT_RULED_OUT) in html_dec_verdicts
    assert (high_conc, SLO_VERDICT_UNDECIDED) in html_dec_verdicts
    assert (high_conc, SLO_VERDICT_RULED_OUT) not in html_dec_verdicts


def test_summarize_pools_envelope_preserves_undecided_c_gt_1_and_osl1(
    disagg_payload: SolvePayload,
) -> None:
    """Pools-only Card 2 summary preserves c > 1 UNDECIDED and osl=1 pools."""
    payload = _make_pools_only_base(disagg_payload)
    scenario = _dict_val(payload["scenario"])
    scenario["tpot_slo_ms"] = 5.0
    dec_base = _dict_val(_list_dicts(payload["decode_pools"])[0])
    dec_c1_ruled = copy.deepcopy(dec_base)
    dec_c1_ruled["concurrency"] = 1
    dec_c1_ruled["slo_met"] = False
    dec_c1_ruled["tpot_floor_ms"] = 12.0
    dec_c1_ruled.pop("slo_verdict", None)

    dec_c8_undecided = copy.deepcopy(dec_base)
    dec_c8_undecided["concurrency"] = _POOL_CONC_HIGH * 2
    dec_c8_undecided["slo_met"] = False
    dec_c8_undecided["tpot_floor_ms"] = 8.5
    dec_c8_undecided.pop("slo_verdict", None)

    payload["decode_pools"] = [dec_c1_ruled, dec_c8_undecided]
    min_tpot_str, _, _, surv_meta = _summarize_pools_envelope(
        payload, default_limit_gb=100.0
    )
    assert min_tpot_str == "8.500"
    assert "1 prefill, 1 decode pools surviving" in surv_meta

    scenario["osl"] = 1
    dec_c1_osl1 = copy.deepcopy(dec_c1_ruled)
    dec_c1_osl1["tpot_floor_ms"] = 9.0
    payload["decode_pools"] = [dec_c1_osl1]
    osl1_tpot_str, _, _, osl1_meta = _summarize_pools_envelope(
        payload, default_limit_gb=100.0
    )
    assert osl1_tpot_str == "9.000"
    assert "1 prefill, 1 decode pools surviving" in osl1_meta


def test_top_k_preserves_frontier_roles_and_html_bounds() -> None:
    """Check HTML Layer-1 physics envelope bounds are invariant to top_k."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.build_example_scenario(
        "coding-agent",
        overrides=rf.ScenarioOverrides(concurrencies=(1, 16, 128), tpot_slo_ms=5.0),
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    html_full = render_html(
        build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes, top_k=None)
    )
    html_k1 = render_html(
        build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes, top_k=1)
    )
    pat_ceil = re.compile(r"Max Output Ceiling.*?([0-9,]+\.[0-9]+)", re.S)
    m_full, m_k1 = pat_ceil.search(html_full), pat_ceil.search(html_k1)
    assert m_full is not None
    assert m_k1 is not None
    assert m_k1.group(1) == m_full.group(1)
    assert "the stats below cover the layouts carried in this report" not in html_k1


def test_pools_only_html_invariant_to_top_k_and_osl1_consistent() -> None:
    """Check pools-only Card 2 stays invariant to top_k and handles OSL=1 cleanly."""
    bundle_q = load_locked_bundle("qwen3_5_397b_fp8.json")
    bundle_g = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    # 1. Undecided prefill pools must not flip to INFEASIBLE under top_k=1/5/10.
    sc_tight = make_scenario(
        "pools-tight-ttft",
        isl=4096,
        osl=256,
        concurrencies=(1,),
        ttft_slo_ms=7.219,
    )
    plan_tight = rf.solve_serving_plan(
        bundle_q.geometry,
        bundle_q.dtypes,
        chip,
        sc_tight,
        disagg_opts(max_chips=8, include_pairs=False, compute_crossovers=False),
    )
    for k_lim in (None, 1, 5, 10):
        html_p = render_html(
            build_solve_payload(
                plan_tight, chip=chip, dtypes=bundle_q.dtypes, top_k=k_lim
            )
        )
        assert "POOLS ONLY (PASS --pairs)" in html_p
        assert "INFEASIBLE" not in html_p
    # 2. Pools-only Card-2 TPOT/HBM bounds stay invariant under top_k=1 vs None.
    sc_g = rf.build_example_scenario(
        "coding-agent",
        overrides=rf.ScenarioOverrides(concurrencies=(1, 16, 128), tpot_slo_ms=5.0),
    )
    plan_g = rf.solve_serving_plan(
        bundle_g.geometry,
        bundle_g.dtypes,
        chip,
        sc_g,
        disagg_opts(max_chips=4, include_pairs=False, compute_crossovers=False),
    )
    h_p_full = render_html(
        build_solve_payload(plan_g, chip=chip, dtypes=bundle_g.dtypes, top_k=None)
    )
    h_p_k1 = render_html(
        build_solve_payload(plan_g, chip=chip, dtypes=bundle_g.dtypes, top_k=1)
    )
    pat_tpot = re.compile(r"Min Bound TPOT.*?([0-9]+\.[0-9]+)", re.S)
    pat_hbm = re.compile(r"Min HBM Footprint.*?([0-9]+\.[0-9]+ / [0-9]+\.[0-9]+)", re.S)
    m_tf, m_tk = pat_tpot.search(h_p_full), pat_tpot.search(h_p_k1)
    m_hf, m_hk = pat_hbm.search(h_p_full), pat_hbm.search(h_p_k1)
    assert m_tf is not None and m_tk is not None and m_tf.group(1) == m_tk.group(1)
    assert m_hf is not None and m_hk is not None and m_hf.group(1) == m_hk.group(1)
    # 3. Pools-only disagg with OSL=1 has no decode phase and must stay feasible.
    sc_osl1 = make_scenario("pools-osl1", isl=4096, osl=1, concurrencies=(1,))
    plan_osl1 = rf.solve_serving_plan(
        bundle_q.geometry,
        bundle_q.dtypes,
        chip,
        sc_osl1,
        disagg_opts(max_chips=8, include_pairs=False, compute_crossovers=False),
    )
    h_osl1 = render_html(
        build_solve_payload(plan_osl1, chip=chip, dtypes=bundle_q.dtypes)
    )
    assert "POOLS ONLY (PASS --pairs)" in h_osl1
    assert "Pools-only disagg mode infeasible" not in h_osl1
    assert "N/A GB" not in h_osl1


def test_pools_only_undecided_and_zero_decode_oom() -> None:
    """Check pools-only disagg with 0 decode pools renders INFEASIBLE without SLO."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario("zero-dec-pools", isl=8192, osl=1024, concurrencies=(1,))
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(
            mode="disagg",
            max_chips=8,
            include_pairs=False,
            hbm_utilization=0.40,
            prefill_topology="2x2x2",
            decode_topology="2x2x1",
            compute_crossovers=False,
        ),
    )
    assert plan.prefill_pools
    assert not plan.decode_pools
    html = render_html(build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes))
    assert "INFEASIBLE" in html
    assert "POOLS ONLY (PASS --pairs)" not in html
    assert "relax SLOs" not in html


def test_html_osl1_tpot_exemption_and_draft_kv_header() -> None:
    """Check HTML respects OSL=1 TPOT-SLO exemption and shows No SLO badge."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "osl1-draft-kv", isl=1024, osl=1, concurrencies=(16,), tpot_slo_ms=0.001
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    html = render_html(build_solve_payload(plan, chip=chip, dtypes=bundle.dtypes))
    assert 'v-meets">Est. Meets' not in html
    assert "No SLO" in html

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
"""HTTP API, static export, headless JS, and CLI tests for the Fusion Workbench."""

from __future__ import annotations

import base64
import dataclasses
import gzip
import http.client
import itertools
import json
import math
import re
import shutil
import socket
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import pytest

from tests.megakernel import advisor_test_helpers
from tests.megakernel.advisor_test_helpers import (
    ADVISOR_DATA_SCRIPT_RE,
    HTTP_STATUS_OK,
    build_engram_host_table,
    build_host_table_profile,
    build_override_sweep_pair,
    build_tp_flip_profiles,
    expect_dict,
    expect_list,
    extract_html_dom_metadata,
    extract_workbench_seed,
    find_js_runtime,
    get_text,
    make_hf_config,
    make_sparse_spec,
    make_workload,
    post_json,
    post_json_ok,
    register_synthetic_config,
    require_js_runtime,
    run_workbench_js,
    run_workbench_js_batch,
    running_workbench_server,
    send_raw_http_bytes,
    wrap_js_driver_for_runtime,
)
from tests.megakernel.test_advisor_calibrate import (
    _build_perfetto_trace,
    _build_xplane_bytes,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    assets,
    cli,
    constants,
    models,
    regimes,
    report,
    serve,
    specs,
    verdict,
    workbench,
)
from vllm_torchtpu.megakernel.advisor.report import _render_flags_pills
from vllm_torchtpu.megakernel.advisor.serve import (
    _apply_base_tuning_defaults,
    _CalibrateSourceOverrides,
    _dispatch_post_route,
    _format_server_url,
    _matches_startup_bucket_schedule,
    _parse_calibrate_source_overrides,
    _resolve_effective_trace_axes,
    _resolve_route_workload,
    _select_server_class,
    _upload_disk_name,
    _WorkbenchServerState,
)
from vllm_torchtpu.megakernel.advisor.workbench import (
    _extract_explicit_base_overrides,
    _initial_shell_fields,
    _initial_warn_banner_text,
    _visible_report_flags,
)
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

HTTP_BAD_REQUEST = 400
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNSUPPORTED_MEDIA = 415
TEST_IPV6_PORT = 8765
QWEN = "qwen3.5-397b"
KIMI = "kimi-k3"
CHIP_TPU7X = "tpu7x"

B_SMALL = 4
B_DEF = 16
B_32 = 32
B_64 = 64
TP_1, TP_2, TP_4, TP_8 = 1, 2, 4, 8
DCP_4, PCP_2, PP_2, PP_8, MB_2, MB_4 = 4, 2, 2, 8, 2, 4
WIDE_EP_256 = 256
CTX_128 = 128
CTX_4K = 4096
CTX_8K = 8192
MIN_MIXED_TOK = 2
MIN_GRID_512 = 512
BAD_TP_3 = 3
CAL_PP_8 = 8
SPEC_TOK_5, SPEC_TOK_7 = 5, 7
CONFIDENCE_COUNT_3 = 3
GRID_CELLS_288 = 288
HEAD_PER_OP_US = 120.0
HEAD_FUSED_US = 20.0
HEAD_DELTA_US = -(HEAD_PER_OP_US - HEAD_FUSED_US)
RESIDUAL_TOL_US = 0.5 * (10.0 ** (-verdict.ROUND_US_DECIMALS))
BROWSER_TIMEOUT_S = 1.5
POLL_INTERVAL_S = 0.05
PCIE_TABLE_BYTES = 64 * 1024**3
PCIE_H2D_BPT = 20_000_000.0
GB2 = 2_000_000_000
EXPECTED_CAL_REQUESTS = 4
MIN_PHASE_MAP_REQS = 2
CTX_1024 = 1024
CTX_2048 = 2048
VMEM_FIT_56 = 56.0
VMEM_OVER_62 = 62.0
VMEM_CUSTOM_40 = 40.0
VMEM_USABLE_TPU7X = 62.0
VMEM_FIT_V6E = 112.0
VMEM_USABLE_V6E = 126.0
OVERFLOW_EXP = 400
OVERFLOW_FLOAT_STR = "1e308"
LITTLES_TPS_500 = 500
LITTLES_TPOT_20 = 20
LITTLES_ALIGNED_16 = 16
CED_WINDOW_2048 = 2048
NON_LOOPBACK_HOST = ".".join(["0"] * 4)

SCOPE_LIST: tuple[str, ...] = ("per_op", "single_layer", "layer_group", "whole_step")
BANNED_JS_PHYSICS: tuple[str, ...] = (
    "evaluateWorkload",
    "computePerTokenVmem",
    "expertsHitBusiest",
    "allReduceCost",
    "dsaStageSeconds",
    "traceEventsToMeas",
    "buildLiveBucketSchedule",
)


def _jrt(val: object) -> object:
    """Round-trip `val` through JSON for exact dict/list parity comparisons."""
    return json.loads(json.dumps(val))


def _scope_dict_map(eval_payload: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Index evaluated report `scopes` list by scope name."""
    rep = expect_dict(eval_payload["report"])
    return {
        str(d["scope"]): d for d in (expect_dict(s) for s in expect_list(rep["scopes"]))
    }


def _xplane_b64() -> str:
    """Encode a default synthetic `.xplane.pb` payload as base64 ASCII."""
    return base64.b64encode(_build_xplane_bytes(synthetic_default=True)).decode("ascii")


def _json_b64(obj: object) -> str:
    """Encode any JSON-serializable object as UTF-8 base64 ASCII."""
    return base64.b64encode(json.dumps(obj).encode("utf-8")).decode("ascii")


BundleT = tuple[
    advisor.ModelProfile,
    advisor.ChipSpec,
    advisor.AdvisorSweepReport,
    str,
    dict[str, object],
]


@pytest.fixture(scope="module")
def wb_cache() -> dict[tuple[str, str], BundleT]:
    """Cache `(profile, chip_spec, sweep, html, seed)` tuples across module tests."""
    return {}


def _cached_bundle(
    cache: dict[tuple[str, str], BundleT],
    model_slug: str = QWEN,
    chip_name: str = CHIP_TPU7X,
) -> BundleT:
    """Fetch or compute one `(profile, chip_spec, sweep, html, seed)` bundle."""
    key = (model_slug, chip_name)
    if key not in cache:
        prof = advisor.resolve_model_profile(model_slug)
        chip = advisor.resolve_chip_spec(chip_name)
        sw = advisor.advise_regimes(prof, chip)
        html_doc = workbench.render_workbench_html(prof, chip, sw, mode="live")
        cache[key] = (prof, chip, sw, html_doc, extract_workbench_seed(html_doc))
    return cache[key]


@pytest.fixture(scope="module")
def qwen_bundle(wb_cache: dict[tuple[str, str], BundleT]) -> BundleT:
    """Return cached workbench bundle for `qwen3.5-397b`."""
    return _cached_bundle(wb_cache, QWEN)


@pytest.fixture(scope="module")
def kimi_bundle(wb_cache: dict[tuple[str, str], BundleT]) -> BundleT:
    """Return cached workbench bundle for `kimi-k3`."""
    return _cached_bundle(wb_cache, KIMI)


@pytest.fixture(scope="module")
def live_qwen_server() -> Generator[tuple[str, int]]:
    """Run one read-only module-scoped loopback workbench server on `qwen3.5-397b`."""
    with running_workbench_server(QWEN, CHIP_TPU7X) as hp:
        yield hp


def _make_ple_csa_profile(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    tables: tuple[str, ...] = ("ple_tbl", "extra_tbl"),
    decode_execution: constants.ExecutionMode = "full",
) -> tuple[models.ModelProfile, advisor.DeploymentPreset]:
    """Build and register a synthetic host-table profile with phase layouts."""
    hts = tuple(
        build_engram_host_table(
            name=tn, layers=(idx + 1,), table_bytes_total=(idx + 1) * GB2
        )
        for idx, tn in enumerate(tables)
    )
    prof = build_host_table_profile(
        name,
        num_layers=8,
        ced_boundary=4,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=CTX_128,
            window_bytes_per_token=1024.0,
            select_tokens=MIN_GRID_512,
        ),
        host_tables=hts,
    )
    d_lay = advisor.ParallelLayout(
        tp=1, ep=TP_8, dp=TP_8, execution=decode_execution, host_table_hbm_overrides=()
    )
    p_lay = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="ced",
        host_table_hbm_overrides=((tables[0], False),) if tables else (),
    )
    preset = models.DeploymentPreset(decode=d_lay, prefill=p_lay)
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, prof.name: preset}),
    )
    return prof, preset


# ---------------------------------------------------------------------------
# 1. Static HTML, Seed Schema, SSR Shell, Waterfall, and Phase-Map Contracts
# ---------------------------------------------------------------------------


def test_workbench_static_html_seed_schema_and_ui_strings(
    tmp_path: Path, qwen_bundle: BundleT
) -> None:
    """Verify `--workbench-html`, zero JS physics, escaping, schema, and CSS/JS copy."""
    prof, chip, sw, live_html, seed = qwen_bundle
    static_out = tmp_path / "wb_static.html"
    assert advisor.main(["--model", QWEN, "--workbench-html", str(static_out)]) == 0
    static_html = static_out.read_text("utf-8")
    assert static_html.startswith("<!DOCTYPE html>")
    for lbl in (
        "wb-topbar",
        "wb-grid",
        'id="advisor-data"',
        "Fusion Workbench",
        "DMA Buffers",
        "Provenance Inspector",
        "Scratchpad Budget",
        "2. Scratchpad &amp; Runtime Priors",
        "<h2>On-Chip Scratchpad Floorplan</h2>",
    ):
        assert lbl in static_html
    assert "PROOF-LADDER" not in static_html.upper()
    for bad_lbl in (
        "Proof-Ladder Inspector",
        "DMA Slots",
        "2 slots",
        "VMEM Budget",
        "VMEM Spatial Floorplan",
        "VMEM &amp; Runtime Priors",
    ):
        assert bad_lbl not in static_html

    js_src = assets.load_workbench_js()
    css_src = assets.load_workbench_css()
    for sym in (*BANNED_JS_PHYSICS, 'aria-label="VMEM Floorplan"', "fastest_scope"):
        assert sym not in js_src
    for js_tok in (
        "DATA.control_schema",
        "DATA.default_kv_page_size",
        'aria-label="On-Chip Scratchpad Floorplan"',
        "setTxt('lbl-dma', `${w.dma_buffers} buffers`);",
    ):
        assert js_tok in js_src
    assert ".wb-pill-kpi" in css_src
    assert "[data-theme-light]" in css_src

    assert seed["mode"] == "live"
    assert seed["model"] == QWEN
    assert seed["default_kv_page_size"] == constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    assert seed["hidden_table_flags"] == sorted(report.HIDDEN_TABLE_FLAGS)
    assert seed["mega_only_flags"] == sorted(report.MEGA_ONLY_FLAGS)
    assert seed["confidence_prov_tags"] == dict(workbench.CONFIDENCE_PROV_TAG)
    ctrl_schema = expect_dict(seed["control_schema"])
    assert {"fields", "pinned_fields"} <= set(ctrl_schema)
    assert "control_ids" not in ctrl_schema
    assert "nullable_reset_fields" not in ctrl_schema
    assert not hasattr(specs, "WORKLOAD_CONTROL_IDS")
    assert set(workbench.PHASE_POLICIES) == set(workbench.WORKBENCH_PHASE_DEFAULTS)
    ph_exp = {k: dict(v) for k, v in workbench.WORKBENCH_PHASE_DEFAULTS.items()}
    assert seed["phase_defaults"] == ph_exp
    assert "zero_floor_report" not in expect_dict(seed["default_eval"])

    xss_sw = dataclasses.replace(sw, model="bad</script><!--xss-->")
    xss_html = workbench.render_workbench_html(prof, chip, xss_sw)
    assert extract_workbench_seed(xss_html)["model"] == "bad</script><!--xss-->"
    script_body = ADVISOR_DATA_SCRIPT_RE.search(xss_html)
    assert script_body is not None
    assert "</script>" not in script_body.group(1)
    assert "<!--" not in script_body.group(1)
    for tok in (
        'id="wb-warn-banner"',
        'id="ctl-cal-stamp-workload"',
        'id="wb-cal-source-preview"',
        "Confidence:",
    ):
        assert tok in live_html


def test_serve_export_html_wires_execution_and_host_tables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `serve --execution --host-table-hbm --export-html` and error paths."""
    with pytest.raises(
        errors.MegakernelConfigError, match=r"Unknown host table override\(s\): bad_tbl"
    ):
        cli.main(
            [
                "serve",
                "--model",
                QWEN,
                "--host-table-hbm",
                "bad_tbl=true",
                "--export-html",
                str(tmp_path / "x.html"),
            ]
        )

    ple_cfg = make_hf_config(
        "dense",
        num_layers=8,
        hidden_size=2560,
        text_overrides={
            "intermediate_size": 7680,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 100_000,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 128,
        },
    )
    ple_p = register_synthetic_config(
        monkeypatch, tmp_path / "ple_exp", "syn-ple", ple_cfg
    )
    ple_docs = {}
    for flag in ("false", "true"):
        out_p = tmp_path / f"ple_{flag}.html"
        argv = [
            "serve",
            "--config",
            str(ple_p),
            "--execution",
            "full",
            "--host-table-hbm",
            f"ple={flag}",
            "--export-html",
            str(out_p),
        ]
        assert cli.main(argv) == 0
        txt = out_p.read_text("utf-8")
        ple_docs[flag] = (txt, extract_workbench_seed(txt))
    assert "fusion_break" in ple_docs["false"][0]
    assert "fusion_break" not in ple_docs["true"][0]
    dec_f = _scope_dict_map(expect_list(ple_docs["false"][1]["regime_evals"])[0])
    dec_t = _scope_dict_map(expect_list(ple_docs["true"][1]["regime_evals"])[0])
    assert dec_f["whole_step"]["feasible"] is False
    assert "fusion_break" in expect_list(dec_f["whole_step"]["blockers"])
    assert dec_t["whole_step"]["feasible"] is True

    ced_cfg = make_hf_config("csa", num_layers=40, ced_boundary=20, sliding_window=128)
    ced_p = register_synthetic_config(
        monkeypatch, tmp_path / "ced_exp", "syn-ced", ced_cfg
    )
    ced_docs = {}
    for ex_mode in ("full", "ced"):
        out_p = tmp_path / f"ced_{ex_mode}.html"
        argv = [
            "serve",
            "--config",
            str(ced_p),
            "--execution",
            ex_mode,
            "--export-html",
            str(out_p),
        ]
        assert cli.main(argv) == 0
        txt = out_p.read_text("utf-8")
        ced_docs[ex_mode] = (txt, extract_workbench_seed(txt))
    assert "fusion_break" not in ced_docs["full"][0]
    assert "fusion_break" in ced_docs["ced"][0]
    pre_full = next(
        _scope_dict_map(ev)
        for ev in expect_list(ced_docs["full"][1]["regime_evals"])
        if expect_dict(ev["report"])["phase"] == "prefill"
    )
    pre_ced = next(
        _scope_dict_map(ev)
        for ev in expect_list(ced_docs["ced"][1]["regime_evals"])
        if expect_dict(ev["report"])["phase"] == "prefill"
    )
    assert pre_full["whole_step"]["feasible"] is True
    assert pre_ced["whole_step"]["feasible"] is False
    assert float(cast("float", pre_ced["per_op"]["compute_us"])) < float(
        cast("float", pre_full["per_op"]["compute_us"])
    )


def test_workbench_ssr_shell_warnings_and_fallbacks(qwen_bundle: BundleT) -> None:
    """Verify SSR KPI pills, warnings grid, partial fallbacks, and floor suffixes."""
    prof, chip, sw, _, seed = qwen_bundle
    base_eval = expect_dict(seed["default_eval"])
    base_rep = dict(expect_dict(base_eval["report"]))

    for conf, tag in workbench.CONFIDENCE_PROV_TAG.items():
        _, _, summary = _initial_shell_fields({**base_rep, "confidence": conf})
        assert conf in summary
        assert f"prov-tag-{tag}" in summary

    flags = (
        "core_limits_pinned",
        "hbm_pool_overflow",
        "multi_call_unmodeled",
        "microbatch_rerun",
        "above_default_buckets",
        "unquantized_default_dtype",
        "objective_split",
        "layout_not_comparable",
        "workload_measurements_dropped(step_time_us;mismatch=batch)",
    )
    for sc, fits in itertools.product(SCOPE_LIST, (True, False)):
        rg = {
            **base_rep,
            "recommended_scope": sc,
            "hbm_fits": fits,
            "flags": list(flags),
        }
        vis = _visible_report_flags(rg)
        pills = _render_flags_pills(flags, recommended_scope=sc, hbm_fits=fits)
        assert vis == re.findall(r'<span class="flag-pill">([^<]+)</span>', pills)
        exp_w = f"Warnings: {' | '.join(vis)}" if vis else ""
        assert _initial_warn_banner_text(rg) == exp_w
    ov_rep = {
        "recommended_scope": "per_op",
        "hbm_fits": None,
        "flags": ["hbm_pool_overflow"],
    }
    assert _visible_report_flags(ov_rep) == ["hbm_pool_overflow"]
    assert _visible_report_flags(None) == []
    assert (
        _initial_warn_banner_text(
            {
                "recommended_scope": "per_op",
                "hbm_fits": True,
                "flags": ["core_limits_pinned"],
            }
        )
        == ""
    )

    assert _initial_shell_fields(None)[1:] == ("-", "-")
    inv_k, inv_p, inv_s = _initial_shell_fields(
        {"verdict": "invalid_config(tp)", "recommended_scope": "per_op", "scopes": []}
    )
    assert inv_p == "INVALID CONFIG"
    assert inv_k["floor"] == "-"
    assert "Confidence:" in inv_s
    oom_k, oom_p, _ = _initial_shell_fields(
        {
            "verdict": "hbm_oom",
            "recommended_scope": "whole_step",
            "scopes": [
                {
                    "scope": "other",
                    "step_bound_us": 12.0,
                    "max_vmem_tokens": 64,
                    "binding_unit": "pcie",
                }
            ],
        }
    )
    assert oom_p == "HBM OOM"
    assert oom_k["bind"] == "pcie"
    assert oom_k["floor"] == "12.0 us"

    empty_seed = workbench.build_workbench_seed(
        prof, chip, dataclasses.replace(sw, regimes=())
    )
    assert isinstance(empty_seed["default_eval"], dict)
    oom_sw = dataclasses.replace(
        sw, regimes=tuple(dataclasses.replace(r, hbm_fits=False) for r in sw.regimes)
    )
    assert "HBM OOM" in workbench.render_workbench_html(prof, chip, oom_sw, mode="live")

    pp8_rep = advisor.advise(
        prof, make_workload("decode", batch=B_DEF, tp=1, ep=1, pp=PP_8), chip
    )
    assert _initial_shell_fields(pp8_rep.to_dict())[0]["floor"].endswith(" (1-stage)")
    mb_wl = make_workload(
        "prefill",
        batch=B_SMALL,
        isl=256,
        chunk_size=0,
        microbatches=MB_2,
        tp=TP_8,
        ep=TP_8,
    )
    mb_rep = advisor.advise(prof, mb_wl, chip)
    assert _initial_shell_fields(mb_rep.to_dict())[0]["floor"].endswith(
        " (1-microbatch)"
    )

    with pytest.raises(TypeError, match="Expected WorkloadSpec or Mapping"):
        workbench.evaluate_workbench_payload(
            prof, cast("Mapping[str, object]", [1]), chip
        )


def test_workbench_waterfall_step_floor_kind_and_guards(qwen_bundle: BundleT) -> None:
    """Verify 5-bar waterfall math, host_head, PP/MB guards, dynamic VMEM, and map."""
    prof, chip, sw, _, _ = qwen_bundle
    wl = make_workload("decode", batch=B_DEF, tp=TP_8, ep=TP_8)
    base_rep = advisor.advise(prof, wl, chip)
    bars = verdict.compute_waterfall_bars(base_rep)
    assert (bars.baseline_scope, bars.target_scope) == (
        "per_op",
        base_rep.recommended_scope,
    )
    comp_sum = (
        bars.compute_delta
        + bars.hbm_delta
        + bars.comm_delta
        + bars.host_head_delta
        + bars.overlap_delta
    )
    assert abs(comp_sum - bars.net_delta) <= RESIDUAL_TOL_US

    hh_wl = dataclasses.replace(
        wl, host_head_per_op_us=HEAD_PER_OP_US, host_head_fused_us=HEAD_FUSED_US
    )
    hh_bars = verdict.compute_waterfall_bars(advisor.advise(prof, hh_wl, chip))
    assert (hh_bars.host_head_delta - bars.host_head_delta) == pytest.approx(
        HEAD_DELTA_US
    )

    pp8_rep = advisor.advise(
        prof, make_workload("decode", batch=B_DEF, tp=1, ep=1, pp=PP_8), chip
    )
    pp_hi = advisor.advise(
        prof, make_workload("decode", batch=B_64, tp=TP_8, ep=TP_8), chip
    )
    with pytest.raises(errors.MegakernelConfigError):
        verdict.compute_waterfall_bars(base_rep, pp8_rep)
    assert (
        verdict.compute_waterfall_bars(base_rep, pp_hi).target_scope
        == base_rep.recommended_scope
    )

    mb2_wl = make_workload(
        "prefill",
        batch=B_SMALL,
        isl=256,
        chunk_size=0,
        microbatches=MB_2,
        tp=TP_8,
        ep=TP_8,
    )
    mb2 = advisor.advise(prof, mb2_wl, chip)
    mb4 = advisor.advise(prof, dataclasses.replace(mb2_wl, microbatches=MB_4), chip)
    mb2_b8 = advisor.advise(prof, dataclasses.replace(mb2_wl, batch=TP_8), chip)
    with pytest.raises(errors.MegakernelConfigError):
        verdict.compute_waterfall_bars(mb2, mb4)
    assert (
        verdict.compute_waterfall_bars(mb2, mb2_b8).target_scope
        == mb2.recommended_scope
    )

    cmap = regimes.build_phase_map_payload(
        prof, chip, sw, options=regimes.PhaseMapOptions(phase="decode")
    )
    assert all(
        "effective_context" in expect_dict(c) for c in expect_list(cmap["cells"])
    )
    core_map = regimes.build_phase_map_payload(
        prof,
        chip,
        sw,
        options=regimes.PhaseMapOptions(phase="decode", base_workload=wl),
    )
    assert expect_list(core_map["cells"])
    assert all(sc.vmem_dynamic_mib >= 0.0 for sc in base_rep.scopes)


def test_workbench_workload_parsing_phase_map_and_layout_resolution(
    monkeypatch: pytest.MonkeyPatch, qwen_bundle: BundleT, kimi_bundle: BundleT
) -> None:
    """Verify mapping/serialized parsers, `spec_tokens`, PCP map, and layout."""
    prof, chip, sw, _, _ = qwen_bundle
    _, _, kimi_sw, _, _ = kimi_bundle
    with pytest.raises(errors.MegakernelConfigError):
        specs.workload_spec_from_serialized(cast("Mapping[str, object]", [1]))
    with pytest.raises(errors.MegakernelConfigError, match="Unknown workload key"):
        specs.workload_spec_from_mapping({"bogus_key": 1})

    parsed = specs.workload_spec_from_mapping(
        {
            "phase": "decode",
            "tp": TP_8,
            "ep": WIDE_EP_256,
            "tiles": Tiles(vmem_mib=60),
            "op_overhead_us": None,
        }
    )
    assert parsed.ep == WIDE_EP_256
    assert parsed.tiles == Tiles(vmem_mib=60)
    assert parsed.op_overhead_us is None
    ser_ov = specs.workload_spec_from_serialized(
        {"phase": "decode", "host_table_hbm_overrides": [["b", False], ["a", True]]}
    )
    assert ser_ov.host_table_hbm_overrides == (("b", False), ("a", True))
    assert ser_ov.effective_host_table_hbm_overrides == (("a", True), ("b", False))

    pcp_base = make_workload("prefill", tp=TP_4, ep=TP_8, dp=TP_2, pcp=PCP_2)
    pcp_map = regimes.build_phase_map_payload(
        prof,
        chip,
        sw,
        options=regimes.PhaseMapOptions(
            phase="prefill", base_workload=pcp_base, include_bucket_schedule=False
        ),
    )
    c0 = next(
        expect_dict(c)
        for c in expect_list(pcp_map["cells"])
        if expect_dict(c)["context"] == regimes.PHASE_CONTEXT_GRID[0]
        and expect_dict(c)["tokens"] == regimes.PHASE_PREFILL_TOKEN_GRID[1]
    )
    assert c0["chunk_size"] == regimes.PHASE_PREFILL_TOKEN_GRID[1] * PCP_2
    assert c0["effective_context"] == c0["chunk_size"]
    repro = advisor.advise(
        prof,
        dataclasses.replace(
            pcp_base,
            batch=cast("int", c0["batch"]),
            isl=cast("int", c0["isl"]),
            context=cast("int", c0["effective_context"]),
            chunk_size=cast("int", c0["chunk_size"]),
            spec_tokens=cast("int", c0["spec_tokens"]),
        ),
        chip,
    )
    assert repro.recommended_scope == c0["recommended_scope"]
    assert repro.active_tokens == c0["active_tokens"]

    # `spec_tokens` resolution paths: preset, ref_spec, DEFAULT_SPEC_TOKENS.
    assert (
        regimes.sweep_reference_workload(kimi_sw, phase="verify").spec_tokens
        == SPEC_TOK_7
    )
    no_verify = dataclasses.replace(
        sw, regimes=tuple(r for r in sw.regimes if r.phase != "verify")
    )
    custom_spec = advisor.advise_regimes(
        prof,
        chip,
        options=advisor.RegimeSweepOptions(
            layout=advisor.ParallelLayout(tp=TP_8, ep=TP_8, spec_tokens=SPEC_TOK_5)
        ),
    )
    assert (
        regimes.sweep_reference_workload(custom_spec, phase="verify").spec_tokens
        == SPEC_TOK_5
    )
    assert (
        regimes.sweep_reference_workload(no_verify, phase="verify").spec_tokens
        == no_verify.parallelism.spec_tokens
    )
    nopreset = advisor.advise_regimes(
        prof, chip, options=advisor.RegimeSweepOptions(deployment_preset=False)
    )
    assert (
        regimes.sweep_reference_workload(nopreset, phase="verify").spec_tokens
        == constants.DEFAULT_SPEC_TOKENS
    )

    # Empty decode overrides, divergent prefill overrides, and phase layout lookup.
    ht_prof, preset = _make_ple_csa_profile(monkeypatch, "unit-phase-lay-prof")
    sat_lay = advisor.ParallelLayout(
        tp=TP_2,
        ep=TP_8,
        dp=TP_4,
        execution="ced",
        host_table_hbm_overrides=(("extra_tbl", False),),
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType(
            {
                **models.DEPLOYMENT_PRESETS,
                ht_prof.name: dataclasses.replace(preset, saturation=sat_lay),
            }
        ),
    )
    ht_sw = advisor.advise_regimes(
        ht_prof,
        chip,
        options=advisor.RegimeSweepOptions(
            base_workload=make_workload(
                execution="ced", host_table_hbm_overrides=(("extra_tbl", True),)
            )
        ),
    )
    assert (
        workbench.resolve_unoverridden_phase_layout(ht_sw, "decode")
        == ht_sw.parallelism
    )
    dec_l = workbench.resolve_unoverridden_phase_layout(
        ht_sw, "decode", profile=ht_prof
    )
    pre_l = workbench.resolve_unoverridden_phase_layout(
        ht_sw, "prefill", profile=ht_prof
    )
    assert (dec_l.execution, dec_l.host_table_hbm_overrides) == ("full", ())
    assert (pre_l.execution, pre_l.host_table_hbm_overrides) == (
        "ced",
        (("ple_tbl", False),),
    )
    sat_sw = dataclasses.replace(
        ht_sw, parallelism=ht_sw.saturation_parallelism or ht_sw.parallelism
    )
    sat_l = workbench.resolve_unoverridden_phase_layout(
        sat_sw, "decode", profile=ht_prof
    )
    assert (sat_l.execution, sat_l.host_table_hbm_overrides) == (
        "ced",
        (("extra_tbl", False),),
    )
    ht_seed = workbench.build_workbench_seed(ht_prof, chip, ht_sw)
    assert expect_dict(ht_seed["layout_axes"])["execution"] == "ced"
    assert (
        expect_dict(expect_dict(ht_seed["phase_layouts"])["decode"])[
            "host_table_hbm_overrides"
        ]
        == ()
    )


# ---------------------------------------------------------------------------
# 2. Serve Override Precedence, Tombstones, Calibration, and HTTP Security
# ---------------------------------------------------------------------------


def test_workbench_serve_override_precedence_and_tombstones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 3-layer precedence, `{}` clear, tombstones, `kv_page_size`, and gating."""
    prof, _ = _make_ple_csa_profile(
        monkeypatch, "serve-prec-prof", tables=("ple_tbl", "extra_tbl", "third_tbl")
    )
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    small_pg, def_pg = (
        constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0],
        constants.TURBOQUANT_DEFAULT_PAGE_SIZE,
    )
    base_wl = dataclasses.replace(
        make_workload(
            execution="ced",
            host_table_hbm_overrides=(("extra_tbl", False), ("third_tbl", True)),
            kv_page_size=small_pg,
            vmem_budget_mib=60.0,
        ),
        vmem_alias=False,
    )
    state = _WorkbenchServerState(prof, chip, base_workload=base_wl)

    for req_ov, exp_ov in (
        (
            {"ple_tbl": None, "extra_tbl": True},
            [["extra_tbl", True], ["ple_tbl", False], ["third_tbl", True]],
        ),
        ({"extra_tbl": None, "third_tbl": None}, [["ple_tbl", False]]),
        ({}, []),
    ):
        req = {
            "phase": "prefill",
            "batch": TP_8,
            "isl": CTX_4K,
            "tp": 1,
            "ep": TP_8,
            "dp": TP_8,
            "host_table_hbm_overrides": req_ov,
        }
        st, body = _dispatch_post_route(state, "/api/advise", req)
        rep_j = expect_dict(expect_dict(_jrt(body))["report"])
        assert int(st) == HTTP_STATUS_OK
        assert rep_j["host_table_hbm_overrides"] == exp_ov

    _, dec_reset = _dispatch_post_route(
        state,
        "/api/advise",
        {"phase": "decode", "batch": TP_8, "isl": MIN_GRID_512, "execution": None},
    )
    assert expect_dict(dec_reset["report"])["execution"] == "full"
    with pytest.raises(errors.MegakernelConfigError, match="Unknown host table"):
        _dispatch_post_route(
            state,
            "/api/advise",
            {"phase": "decode", "host_table_hbm_overrides": {"missing_tbl": None}},
        )

    _, inherit_body = _dispatch_post_route(
        state, "/api/advise", {"phase": "decode", "vmem_alias": None}
    )
    assert expect_dict(inherit_body["report"])["vmem_budget_mib"] == pytest.approx(60.0)
    _, reset_body = _dispatch_post_route(
        state,
        "/api/advise",
        {"phase": "decode", "op_overhead_us": None, "vmem_budget_mib": None},
    )
    default_vmem_mib = advisor.advise(prof, make_workload(), chip).vmem_budget_mib
    assert expect_dict(reset_body["report"])["vmem_budget_mib"] == pytest.approx(
        default_vmem_mib
    )
    assert not _matches_startup_bucket_schedule(
        dataclasses.replace(base_wl, execution="full"), state.sweep
    )
    assert not _matches_startup_bucket_schedule(
        dataclasses.replace(base_wl, host_table_hbm_overrides=(("ple_tbl", True),)),
        state.sweep,
    )
    assert (
        _jrt(
            _dispatch_post_route(state, "/api/phase_map", {"phase": "prefill"})[1][
                "phase"
            ]
        )
        == "prefill"
    )

    eff_wl = dataclasses.replace(
        make_workload(), efficiency=advisor.EfficiencySpec(eta_dense=0.42, eta_hbm=0.81)
    )
    eff_state = _WorkbenchServerState(prof, chip, base_workload=eff_wl)
    eff_req: dict[str, object] = {"phase": "decode", "efficiency": {"eta_dense": 0.91}}
    _, eff_ok = _dispatch_post_route(eff_state, "/api/advise", eff_req)
    _, _, eff_resolved = _resolve_route_workload(eff_state, eff_req, frozenset())
    assert eff_resolved.efficiency == dataclasses.replace(
        eff_wl.efficiency, eta_dense=0.91
    )
    assert expect_dict(eff_ok["report"])["hbm_fits"] in (True, False)
    with pytest.raises(errors.MegakernelConfigError, match="Cannot specify both"):
        _dispatch_post_route(
            eff_state,
            "/api/advise",
            {"efficiency": {"eta_dense": 0.5}, "eta_dense": 0.6},
        )

    _, kv_prof = build_tp_flip_profiles()
    kv_state = _WorkbenchServerState(
        kv_prof, chip, base_workload=make_workload(kv_page_size=small_pg)
    )
    kv_req = {
        "phase": "decode",
        "batch": MIN_GRID_512,
        "isl": CTX_4K,
        "context": CTX_4K,
        "tp": TP_8,
        "ep": 1,
    }
    _, sm_r = _dispatch_post_route(kv_state, "/api/advise", kv_req)
    _, df_r = _dispatch_post_route(
        kv_state, "/api/advise", {**kv_req, "kv_page_size": def_pg}
    )
    assert expect_dict(sm_r["report"])["hbm_fits"] is False
    assert expect_dict(df_r["report"])["hbm_fits"] is True


def test_serve_allowlists_mesh_defaults_and_startup_measurements(
    tmp_path: Path, kimi_bundle: BundleT
) -> None:
    """Verify `STARTUP_SWEPT_FIELDS`, `kimi-k3` defaults, and startup calibration."""
    assert set(serve.STARTUP_SWEPT_FIELDS) < set(specs.ALLOWED_WORKLOAD_MAPPING_KEYS)
    assert {"execution", "host_table_hbm_overrides", "layout_execution"} <= set(
        serve.STARTUP_SWEPT_FIELDS
    )
    assert serve.validate_loopback_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(errors.MegakernelConfigError, match="loopback"):
        serve.validate_loopback_host(NON_LOOPBACK_HOST)

    k_prof, k_chip, k_sw, _, _ = kimi_bundle
    assert k_sw.prefill_parallelism is not None
    k_state = _WorkbenchServerState(k_prof, k_chip)
    _, k_pre = _dispatch_post_route(
        k_state, "/api/advise", {"phase": "prefill", "batch": TP_8, "isl": CTX_4K}
    )
    assert expect_dict(k_pre["report"])["layout"] == k_sw.prefill_parallelism.label()

    xplane_p = tmp_path / "startup.xplane.pb"
    xplane_p.write_bytes(_build_xplane_bytes(synthetic_default=True))
    cal_p = tmp_path / "startup_cal.json"
    advisor.calibrate_trace(
        xplane_p, cal_p, options=advisor.CalibrateOptions(chip=CHIP_TPU7X, model=QWEN)
    )
    meas = advisor.load_measurements(cal_p)
    q_prof = advisor.resolve_model_profile(QWEN)
    q_sw = advisor.advise_regimes(
        q_prof, k_chip, options=advisor.RegimeSweepOptions(measurements=meas)
    )
    cal_html = workbench.render_workbench_html(
        q_prof, k_chip, q_sw, mode="live", measurements=meas
    )
    assert workbench.calibrated_source_label(meas) is not None
    assert extract_workbench_seed(cal_html)["measurements_source"] is not None


def test_serve_live_http_transport_and_security(
    live_qwen_server: tuple[str, int],
) -> None:
    """Verify live HTTP routes, Host/Origin/CT 403/415, 404, 413, and smuggling 400."""
    host, port = live_qwen_server
    st_get, body_get = get_text(host, port, "/")
    assert st_get == HTTP_STATUS_OK
    assert 'id="advisor-data"' in body_get
    assert get_text(host, port, "/does-not-exist")[0] == HTTP_NOT_FOUND
    assert post_json(host, port, "/api/unknown", {})[0] == HTTP_NOT_FOUND

    adv_ok = post_json_ok(
        host,
        port,
        "/api/advise",
        {"phase": "decode", "batch": B_DEF, "context": CTX_8K},
    )
    assert set(adv_ok) == {"report", "waterfall"}
    pm_ok = post_json_ok(host, port, "/api/phase_map", {"phase": "decode"})
    assert pm_ok["token_grid"] == list(regimes.PHASE_TOKEN_GRID)
    assert expect_list(pm_ok["cells"])

    # Security: bad Host (403), bad Origin (403), same-origin (200), non-JSON CT (415).
    assert (
        get_text(host, port, "/", headers={"Host": "evil.example:80"})[0]
        == HTTP_FORBIDDEN
    )
    assert (
        post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode"},
            headers={"Origin": "https://evil.example"},
        )[0]
        == HTTP_FORBIDDEN
    )
    same_hdr = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
    assert (
        post_json(host, port, "/api/advise", {"phase": "decode"}, headers=same_hdr)[0]
        == HTTP_STATUS_OK
    )
    lh_srv = serve.create_workbench_server(
        model=QWEN, chip=CHIP_TPU7X, host="localhost", port=0
    )
    try:
        assert f"http://localhost:{lh_srv.server_address[1]}" in lh_srv.allowed_origins
    finally:
        lh_srv.server_close()
    assert (
        post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode"},
            headers={"Content-Type": "text/plain"},
        )[0]
        == HTTP_UNSUPPORTED_MEDIA
    )

    for exp_st, hdrs, body_txt in (
        (
            HTTP_UNSUPPORTED_MEDIA,
            "Content-Type: application/json\r\n"
            "Content-Type: text/plain\r\n"
            "Content-Length: 2",
            "{}",
        ),
        (
            HTTP_BAD_REQUEST,
            "Content-Type: application/json\r\nTransfer-Encoding: chunked",
            "2\r\n{}\r\n0\r\n\r\n",
        ),
        (
            HTTP_BAD_REQUEST,
            "Content-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 99",
            "{}",
        ),
        (
            HTTP_BAD_REQUEST,
            "Content-Type: application/json\r\nContent-Length: 11",
            '{"pp": NaN}',
        ),
        (
            HTTP_BAD_REQUEST,
            "Content-Type: application/json\r\nContent-Length: 3",
            "[1]",
        ),
    ):
        raw = (
            f"POST /api/advise HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"{hdrs}\r\nConnection: close\r\n\r\n{body_txt}"
        )
        assert send_raw_http_bytes(host, port, raw.encode("ascii"))[0] == exp_st

    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        conn.putrequest("POST", "/api/calibrate")
        conn.putheader("Content-Type", "application/json")
        conn.putheader(
            "Content-Length", str(serve.MAX_TRACE_UPLOAD_JSON_BODY_BYTES + 1024)
        )
        conn.endheaders()
        assert conn.getresponse().status == HTTP_PAYLOAD_TOO_LARGE
    finally:
        conn.close()


def test_serve_calibrate_security_atomicity_and_trace_dims() -> None:
    """Verify trace uploads, rollback, prior reset, zero-empirical check, and lock."""
    perf_b64 = _json_b64(_build_perfetto_trace(synthetic_default=True))
    xp_b64 = _xplane_b64()
    prior_doc = {
        "schema": "advisor.measurements.v1",
        "source": {"kind": "architectural_prior", "chip": CHIP_TPU7X, "model": QWEN},
    }

    with running_workbench_server(QWEN, CHIP_TPU7X) as (host, port):
        gz_b64 = base64.b64encode(gzip.compress(base64.b64decode(perf_b64))).decode(
            "ascii"
        )
        for fn, b64 in (
            ("s.json", perf_b64),
            ("s.json.gz", gz_b64),
            ("s.xplane.pb", xp_b64),
        ):
            st, body = post_json(
                host, port, "/api/calibrate", {"filename": fn, "content_base64": b64}
            )
            assert st == HTTP_STATUS_OK
            assert body["active"] is True
            assert "launch_gap_us" in expect_dict(body["measurements"])
        res_prior = post_json_ok(
            host,
            port,
            "/api/calibrate",
            {"filename": "prior.json", "content_base64": _json_b64(prior_doc)},
        )
        assert res_prior["active"] is False

        too_big = base64.b64encode(b"x" * (serve.MAX_TRACE_UPLOAD_BYTES + 1)).decode(
            "ascii"
        )
        bad_uploads: tuple[tuple[dict[str, object], int], ...] = (
            (
                {"filename": "../evil.json", "content_base64": perf_b64},
                HTTP_BAD_REQUEST,
            ),
            ({"filename": "", "content_base64": perf_b64}, HTTP_BAD_REQUEST),
            ({"filename": "bad.txt", "content_base64": perf_b64}, HTTP_BAD_REQUEST),
            (
                {
                    "filename": "zero.json",
                    "content_base64": _json_b64({"traceEvents": []}),
                },
                HTTP_BAD_REQUEST,
            ),
            (
                {
                    "filename": "corrupt.json",
                    "content_base64": base64.b64encode(b"{bad").decode("ascii"),
                },
                HTTP_BAD_REQUEST,
            ),
            (
                {"filename": "badb64.json", "content_base64": "!!!not-b64!!!"},
                HTTP_BAD_REQUEST,
            ),
            ({"filename": "bad_type.json", "content_base64": 123}, HTTP_BAD_REQUEST),
            (
                {"filename": "big.json", "content_base64": too_big},
                HTTP_PAYLOAD_TOO_LARGE,
            ),
        )
        for pay, exp_st in bad_uploads:
            assert post_json(host, port, "/api/calibrate", pay)[0] == exp_st

        cal_pay = {
            "filename": "dims.xplane.pb",
            "content_base64": xp_b64,
            "phase": "decode",
            "batch": B_DEF,
            "tp": 1,
            "ep": TP_4,
            "dp": 1,
            "pp": 1,
            "dcp": DCP_4,
            "pcp": PCP_2,
            "scope": "per_op",
        }
        st_dim, cal_dim = post_json(host, port, "/api/calibrate", cal_pay)
        assert st_dim == HTTP_STATUS_OK
        assert (
            expect_dict(expect_dict(cal_dim["measurements"])["source"])["tp"] == DCP_4
        )
        adv_req = {
            "phase": "decode",
            "batch": B_DEF,
            "context": CTX_4K,
            "tp": 1,
            "ep": TP_4,
            "dp": 1,
            "pp": 1,
            "dcp": DCP_4,
            "pcp": PCP_2,
        }
        adv_dim = post_json_ok(host, port, "/api/advise", adv_req)
        assert expect_dict(adv_dim["report"])["confidence"] == "validated_end_to_end"

        precal = {
            "schema": "advisor.measurements.v1",
            "source": {
                "kind": "xplane",
                "file": "p.xplane.pb",
                "chip": CHIP_TPU7X,
                "model": QWEN,
                "phase": "decode",
                "batch": B_DEF,
                "tp": TP_8,
                "ep": TP_8,
                "pp": 1,
                "dcp": 1,
                "pcp": 1,
                "scope": "per_op",
            },
            "step_time_us": {"p50": 1200.0, "n": 5},
        }
        pc_b64 = _json_b64(precal)
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {"filename": "pc.json", "content_base64": pc_b64, "pp": CAL_PP_8},
            )[0]
            == HTTP_BAD_REQUEST
        )
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {"filename": "pc.json", "content_base64": pc_b64, "batch": B_32},
            )[0]
            == HTTP_BAD_REQUEST
        )
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {"filename": "pc.json", "content_base64": pc_b64, "tp": TP_8},
            )[0]
            == HTTP_STATUS_OK
        )

    # Concurrent `_calibration_lock` serialization + NaN rollback.
    prof = advisor.resolve_model_profile(QWEN)
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    state = _WorkbenchServerState(prof, chip)
    _dispatch_post_route(
        state,
        "/api/calibrate",
        {"filename": "seed.xplane.pb", "content_base64": xp_b64},
    )
    before_snap = state.snapshot()
    assert before_snap[0] is not None
    with pytest.raises(ValueError, match="nan"):
        state.commit_calibration(None, {"bad": float("nan")})
    assert state.snapshot() == before_snap
    results: list[str] = []

    def _worker(tag: str) -> None:
        """Exercise concurrent `_calibration_lock` access."""
        resp = state.commit_calibration(None, {**prior_doc, "tag": tag})
        results.append(str(expect_dict(resp["measurements"])["tag"]))

    threads = [threading.Thread(target=_worker, args=(f"t{i}",)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
    assert sorted(results) == ["t0", "t1", "t2", "t3"]


def test_serve_calibrate_source_override_validation_and_288_grid() -> None:
    """Verify calibration override errors and 288-cell effective-axis parity grid."""
    bad_bodies: tuple[tuple[dict[str, object], str], ...] = (
        ({"batch": 0}, "batch must be >= 1"),
        ({"batch": True}, "batch must be >= 1"),
        ({"ep": 0}, "ep must be >= 1"),
        ({"dp": 0}, "dp must be >= 1"),
        ({"pp": 0}, "pp must be >= 1"),
        ({"tp": BAD_TP_3}, "tp must be a power of 2"),
        ({"dcp": BAD_TP_3}, "dcp must be a power of 2"),
        ({"pcp": BAD_TP_3}, "pcp must be a power of 2"),
        ({"scope": ""}, "scope must be one of"),
        ({"scope": "bogus"}, "scope must be one of"),
    )
    for bad_body, pat in bad_bodies:
        with pytest.raises(errors.MegakernelConfigError, match=pat):
            _parse_calibrate_source_overrides(bad_body)

    profile = advisor.resolve_model_profile(QWEN)
    phases: tuple[specs.Phase, ...] = ("decode", "verify", "prefill", "mixed")
    cells = 0
    for phase, tp, dcp, pcp, pp in itertools.product(
        phases, (1, 2, 4, 8), (1, 2, 4), (1, 2, 4), (1, PP_2)
    ):
        ov = _CalibrateSourceOverrides(
            phase=phase,
            batch=B_DEF,
            tp=tp,
            ep=TP_8,
            dp=1,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
            scope="per_op",
        )
        eff_tp, eff_dcp, eff_pcp = _resolve_effective_trace_axes(ov, phase)
        meas = specs.MeasurementsData(
            source_desc="grid",
            source_kind="xplane",
            source_chip=CHIP_TPU7X,
            source_model=profile.name,
            source_phase=phase,
            source_batch=B_DEF,
            source_tp=eff_tp,
            source_ep=TP_8,
            source_dp=1,
            source_pp=pp,
            source_dcp=eff_dcp,
            source_pcp=eff_pcp,
            source_scope="per_op",
            step_unit="per_stage" if pp > 1 else "",
            step_time_us=1200.0,
        )
        wl = advisor.WorkloadSpec(
            phase=phase, batch=B_DEF, tp=tp, ep=TP_8, dp=1, pp=pp, dcp=dcp, pcp=pcp
        )
        scoped = advisor.measurements_for_workload(
            meas, wl, profile=profile, chip_name=CHIP_TPU7X, require_source_dims=True
        )
        assert scoped is not None
        assert scoped.step_time_us == meas.step_time_us
        cells += 1
    assert cells == GRID_CELLS_288


# ---------------------------------------------------------------------------
# 3. Serve CLI, IPv6/Port Validation, and Live Browser Launch Synchronization
# ---------------------------------------------------------------------------


def test_serve_cli_flags_help_port_ipv6_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `serve` help, port/IPv6 checks, exclusions, defaults, and logging."""
    assert "serve" in cli.build_parser().format_help()
    srv_parser = cli.build_serve_arg_parser()
    srv_help = " ".join(srv_parser.format_help().partition("\noptions:\n")[2].split())
    assert "--execution {full,ced}" in srv_help
    assert "--host-table-hbm HOST_TABLE_HBM" in srv_help
    parsed_srv = srv_parser.parse_args(
        ["--execution", "ced", "--host-table-hbm", "engram_l1=true"]
    )
    assert parsed_srv.execution == "ced"
    assert parsed_srv.host_table_hbm == ["engram_l1=true"]

    with pytest.raises(errors.MegakernelConfigError, match="--port"):
        serve.WorkbenchServerOptions(port=True)
    with pytest.raises(errors.MegakernelConfigError, match="pp must be >= 1"):
        serve.WorkbenchServerOptions(pp=0)
    assert (
        _format_server_url("::1", TEST_IPV6_PORT) == f"http://[::1]:{TEST_IPV6_PORT}/"
    )
    assert _select_server_class("::1").address_family == socket.AF_INET6

    for bad_argv in (
        ["serve", "--model", ""],
        ["serve", "--host", NON_LOOPBACK_HOST, "--no-browser"],
        ["serve", "--export-html", str(tmp_path / "x.html"), "--port", "9000"],
        [
            "--model",
            QWEN,
            "--workbench-html",
            str(tmp_path / "w.html"),
            "--batch",
            "16",
        ],
        ["--model", QWEN, "--workbench-html", str(tmp_path / "w.html"), "--unresolved"],
    ):
        with pytest.raises(errors.MegakernelConfigError):
            cli.main(bad_argv)
    with pytest.raises(SystemExit):
        cli.main(["serve", "--model", QWEN, "--config", str(tmp_path / "c.json")])

    seen_opts: list[tuple[str | models.ModelProfile, serve.WorkbenchServerOptions]] = []

    def _cap_srv(
        *,
        model: str | models.ModelProfile,
        options: serve.WorkbenchServerOptions | None = None,
        **_kwargs: object,
    ) -> int:
        """Capture `run_workbench_server` arguments without binding a port."""
        seen_opts.append((model, options or serve.WorkbenchServerOptions()))
        return 0

    monkeypatch.setattr(cli, "run_workbench_server", _cap_srv)
    assert cli.main(["serve", "--no-browser", "--execution", "ced"]) == 0
    cap_model, cap_opts = seen_opts[-1]
    assert isinstance(cap_model, models.ModelProfile)
    assert cap_model.name == advisor.resolve_model_profile(cli.DEFAULT_SERVE_MODEL).name
    assert cap_opts.base_workload is not None
    assert cap_opts.base_workload.execution == "ced"

    coll = tmp_path / "coll.html"
    with pytest.raises(errors.MegakernelConfigError):
        cli.main(["--model", QWEN, "--html", str(coll), "--workbench-html", str(coll)])

    def _noop_serve(*_unused: object, **_unused_kw: object) -> None:
        """Exit immediately instead of blocking inside `serve_forever`."""

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", _noop_serve)
    opts_nb = serve.WorkbenchServerOptions(port=0, open_browser=False)
    assert serve.run_workbench_server(model=QWEN, chip=CHIP_TPU7X, options=opts_nb) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Megakernel advisor workbench listening at http://" in captured.err


def test_run_workbench_server_opens_browser_after_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `run_workbench_server` opens browser after `serve_forever` starts."""
    serve_entered = threading.Event()
    entered_before_open: list[bool] = []
    opened_status: list[int] = []
    opened_errors: list[Exception] = []
    active_server: list[serve._WorkbenchHTTPServer] = []

    orig_create = serve.create_workbench_server
    orig_serve_forever = ThreadingHTTPServer.serve_forever

    def _capture_create(
        *,
        model: str | advisor.ModelProfile,
        chip: str | advisor.ChipSpec = constants.DEFAULT_CHIP,
        host: str | None = None,
        port: int | None = None,
        options: serve.WorkbenchServerOptions | None = None,
    ) -> serve._WorkbenchHTTPServer:
        """Capture live server instance so the callback can shut it down cleanly."""
        srv = orig_create(model=model, chip=chip, host=host, port=port, options=options)
        active_server.append(srv)
        return srv

    def _spy_serve_forever(server: ThreadingHTTPServer) -> None:
        """Mark accept-loop entry and run with a short poll interval."""
        if opened_errors or (entered_before_open and not entered_before_open[-1]):
            raise KeyboardInterrupt
        serve_entered.set()
        orig_serve_forever(server, poll_interval=POLL_INTERVAL_S)

    def _probe_browser_open(url: str) -> bool:
        """Verify server answers HTTP 200 inside the browser-open callback."""
        entered = serve_entered.is_set()
        entered_before_open.append(entered)
        try:
            host_name, port_str = url.removeprefix("http://").rstrip("/").rsplit(":", 1)
            conn = http.client.HTTPConnection(
                host_name, int(port_str), timeout=BROWSER_TIMEOUT_S
            )
            try:
                conn.request("GET", "/")
                resp = conn.getresponse()
                resp.read()
                opened_status.append(resp.status)
            finally:
                conn.close()
        except (OSError, http.client.HTTPException) as exc:
            opened_errors.append(exc)
        finally:
            if entered and active_server:
                active_server[0].shutdown()
        return True

    monkeypatch.setattr(serve, "create_workbench_server", _capture_create)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", _spy_serve_forever)
    monkeypatch.setattr(serve.webbrowser, "open", _probe_browser_open)
    opts = serve.WorkbenchServerOptions(host="127.0.0.1", port=0, open_browser=True)
    rc = serve.run_workbench_server(model=QWEN, chip=CHIP_TPU7X, options=opts)
    assert rc == 0
    assert entered_before_open == [True]
    assert not opened_errors
    assert opened_status == [HTTP_STATUS_OK]


# ---------------------------------------------------------------------------
# 4. Headless JS Runner + Unified Batched JS DOM / Window.* Handler Suite
# ---------------------------------------------------------------------------


def test_workbench_js_runner_supports_node_and_gjs_shim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify shared JS runner resolves `node`/`nodejs`/`gjs` and injects `print`."""
    for cand, path in (
        ("node", "/usr/bin/node"),
        ("nodejs", "/usr/bin/nodejs"),
        ("gjs", "/usr/bin/gjs"),
    ):
        monkeypatch.setattr(
            shutil, "which", lambda n, c=cand, p=path: p if n == c else None
        )
        assert find_js_runtime() == path
    monkeypatch.setattr(shutil, "which", {}.get)
    assert find_js_runtime() is None

    driver = tmp_path / "shim_probe.js"
    driver.write_text("print(JSON.stringify({ok: true}));\n", encoding="utf-8")
    wrapped_txt = wrap_js_driver_for_runtime(driver).read_text("utf-8")
    assert "globalThis.print" in wrapped_txt
    assert "print(JSON.stringify({ok: true}));" in wrapped_txt

    async def _ok(_exe: str, _path: Path) -> tuple[int, str, str]:
        """Return synthetic JSON output."""
        return 0, '{"ok": true}\n', ""

    async def _fail(_exe: str, _path: Path) -> tuple[int, str, str]:
        """Return non-zero error exit."""
        return 1, "", "syntax error"

    monkeypatch.setattr(advisor_test_helpers, "exec_js_script", _ok)
    assert json.loads(run_workbench_js("/usr/bin/node", driver)) == {"ok": True}
    monkeypatch.setattr(advisor_test_helpers, "exec_js_script", _fail)
    with pytest.raises(AssertionError, match="node exited 1: syntax error"):
        run_workbench_js("/usr/bin/node", driver)


def _build_core_js_cases(
    tmp_path: Path, qwen_bundle: BundleT
) -> list[dict[str, object]]:
    """Build core DOM, calibration, `7` `window.*`, and waterfall JS batch cases."""
    prof, chip, sw, wb_html, seed = qwen_bundle
    q_meta = extract_html_dom_metadata(wb_html)
    regimes_q, evals_q = expect_list(seed["regimes"]), expect_list(seed["regime_evals"])

    def _has_split(ev: object, *, multi: bool) -> bool:
        """Check whether an evaluated regime has a feasible 1-pass or >1-pass scope."""
        scs = expect_list(expect_dict(expect_dict(ev)["report"])["scopes"])
        return any(
            expect_dict(s).get("feasible")
            and (
                int(cast("int", expect_dict(s).get("num_vmem_splits"))) > 1
                if multi
                else expect_dict(s).get("num_vmem_splits") == 1
            )
            for s in scs
        )

    single_idx = next(i for i, ev in enumerate(evals_q) if _has_split(ev, multi=False))
    multi_idx = next(i for i, ev in enumerate(evals_q) if _has_split(ev, multi=True))
    multi_sc = next(
        str(expect_dict(s)["scope"])
        for s in expect_list(
            expect_dict(expect_dict(evals_q[multi_idx])["report"])["scopes"]
        )
        if expect_dict(s).get("feasible")
        and int(cast("int", expect_dict(s).get("num_vmem_splits"))) > 1
    )
    verify_idx = next(
        i
        for i, r in enumerate(regimes_q)
        if expect_dict(expect_dict(r)["workload"])["phase"] == "verify"
    )
    mixed_map = regimes.build_phase_map_payload(
        prof, chip, sw, options=regimes.PhaseMapOptions(phase="mixed")
    )

    base_rep = dict(expect_dict(expect_dict(seed["default_eval"])["report"]))
    wf = expect_dict(seed["default_eval"])["waterfall"]
    conf_seed: dict[str, object] = {
        **seed,
        "regimes": regimes_q[:CONFIDENCE_COUNT_3],
        "regime_evals": [
            {
                "report": {
                    **base_rep,
                    "recommended_scope": "single_layer",
                    "hbm_fits": True,
                    "confidence": "validated_end_to_end",
                    "flags": [
                        "core_limits_pinned",
                        "hbm_pool_overflow",
                        "microbatch_rerun",
                        "workload_measurements_dropped(step_time_us;mismatch=batch)",
                    ],
                },
                "waterfall": wf,
            },
            {
                "report": {
                    **base_rep,
                    "recommended_scope": "per_op",
                    "hbm_fits": False,
                    "confidence": "bounded",
                    "flags": [
                        "core_limits_pinned",
                        "microbatch_rerun",
                        "hbm_pool_overflow",
                    ],
                },
                "waterfall": wf,
            },
            {
                "report": {
                    **base_rep,
                    "recommended_scope": "per_op",
                    "hbm_fits": True,
                    "confidence": "prior_only",
                    "flags": ["core_limits_pinned"],
                },
                "waterfall": wf,
            },
        ],
    }
    conf_seed["default_eval"] = expect_list(conf_seed["regime_evals"])[0]
    b64_wl = advisor.WorkloadSpec(
        phase="decode", batch=B_64, tp=TP_8, ep=TP_8, dcp=DCP_4
    )
    b64_prior = _jrt(workbench.evaluate_workbench_payload(prof, b64_wl, chip))
    xp_p = tmp_path / "batch_cal.xplane.pb"
    xp_p.write_bytes(_build_xplane_bytes(synthetic_default=True))
    cal_j = tmp_path / "batch_cal.json"
    advisor.calibrate_trace(
        xp_p, cal_j, options=advisor.CalibrateOptions(chip=CHIP_TPU7X, model=QWEN)
    )
    meas = advisor.load_measurements(cal_j)
    cal_sw = advisor.advise_regimes(
        prof, chip, options=advisor.RegimeSweepOptions(measurements=meas)
    )
    cal_seed = extract_workbench_seed(
        workbench.render_workbench_html(prof, chip, cal_sw, mode="live")
    )
    b64_cal = _jrt(
        workbench.evaluate_workbench_payload(prof, b64_wl, chip, measurements=meas)
    )

    pp8_eval = _jrt(
        workbench.evaluate_workbench_payload(
            prof, make_workload("decode", batch=B_DEF, tp=1, ep=1, pp=PP_8), chip
        )
    )
    oom_eval = {
        **expect_dict(seed["default_eval"]),
        "report": {**base_rep, "verdict": "hbm_oom", "hbm_fits": False},
    }
    pass_seed: dict[str, object] = {
        **seed,
        "regimes": [*regimes_q, regimes_q[0], regimes_q[0]],
        "regime_evals": [*evals_q, pp8_eval, oom_eval],
    }
    pp8_idx, oom_idx = len(evals_q), len(evals_q) + 1
    return [
        {
            "name": "pin_controls_and_7_window_handlers",
            "seed": seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": seed["default_eval"],
                "/api/phase_map": mixed_map,
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 8; i++) await Promise.resolve();
                }};
                window.wbPinRegime(0, 'A');
                const pinReq = state.requests.length;
                window.wbSetView('audit');
                const auditActive = (
                  byId('btn-view-audit').classList.contains('active')
                  && byId('view-workbench').classList.contains('view-hidden')
                );
                window.wbSetView('workbench');
                window.wbSetStageTab('phase');
                await flush();
                window.wbSetPhaseMapMode('core_ready');
                const mapCore = byId('wb-phase-map-svg').innerHTML;
                window.wbCopyBucketSchedule();
                window.toggleTheme();
                const docEl = document.documentElement;
                const themeOn = docEl.hasAttribute('data-theme-light');
                window.wbSetDispatchRegime('zero_floor');
                await flush();
                const drActive = drBtns
                  .filter((b) => b.classList.contains('active-a'))
                  .map((b) => b.dataset.regime);
                window.wbSetStageTab('arena');
                byId('ctl-arena-scope').value = 'layer_group';
                window.wbOnArenaScope();
                const lgSvg = byId('wb-vmem-arena-svg').innerHTML;
                window.wbPinRegime({verify_idx}, 'A');
                const verifyMin = byId('ctl-seq-tokens').min;
                window.wbSelectPhaseCell({MIN_MIXED_TOK}, {CTX_4K});
                await flush();
                const advReqs = state.requests.filter((r) => r.route === '/api/advise');
                const lastAdv = advReqs.slice(-1)[0];
                return {{
                  pinReq, auditActive, mapHasSvg: mapCore.includes('<svg'),
                  clipLen: state.clipboard.length, themeOn, drActive, lgSvg,
                  verifyMin, afterMixedMin: byId('ctl-seq-tokens').min,
                  afterMixedVal: byId('ctl-seq-tokens').value,
                  mixedBody: lastAdv.body,
                }};
            """,
        },
        {
            "name": "pass_pluralization_pp8_oom_and_fmtctx",
            "seed": pass_seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": seed["default_eval"],
                "/api/phase_map": seed["phase_map"],
            },
            "code": f"""
                window.wbPinRegime({single_idx}, 'A');
                const sArena = byId('wb-vmem-arena-svg').innerHTML;
                window.wbPinRegime({multi_idx}, 'A');
                byId('ctl-arena-scope').value = {json.dumps(multi_sc)};
                window.wbOnArenaScope();
                const mArena = byId('wb-vmem-arena-svg').innerHTML;
                const mTime = byId('wb-scope-timeline-svg').innerHTML;
                byId('ctl-context').value = '{MIN_GRID_512}';
                window.wbOnControl();
                const ctx512 = byId('lbl-context').textContent;
                window.wbPinRegime({pp8_idx}, 'A');
                const ppFloor = byId('wb-kpi-floor').textContent;
                window.wbPinRegime({oom_idx}, 'A');
                return {{
                  sArena, mArena, mTime, ctx512, ppFloor,
                  oomPill: byId('wb-verdict-pill').textContent,
                }};
            """,
        },
        {
            "name": "confidence_flags_stamp_pick_and_drop",
            "seed": conf_seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": conf_seed["default_eval"],
                "/api/phase_map": conf_seed["phase_map"],
                "/api/calibrate": {"measurements_source": "cal.json"},
            },
            "code": """
                const flush = async () => {
                  for (let i = 0; i < 8; i++) await Promise.resolve();
                };
                const s0 = byId('wb-verdict-summary').innerHTML;
                const w0 = byId('wb-warn-banner').textContent;
                window.wbPinRegime(1, 'A');
                const w1 = byId('wb-warn-banner').textContent;
                const s1 = byId('wb-verdict-summary').innerHTML;
                byId('ctl-tp').value = '2';
                byId('ctl-dp').value = '4';
                byId('ctl-ep').value = '8';
                window.wbOnCalStampChange();
                const previewOn = byId('wb-cal-source-preview').textContent;
                await window.wbUploadCalibrationFile(mkFile('raw.xplane.pb', [1, 2]));
                const precal = {schema: 'advisor.measurements.v1', source: {batch: 16}};
                await window.wbUploadCalibrationFile(mkFile('precal.json', precal));
                byId('ctl-cal-stamp-workload').checked = false;
                window.wbOnCalStampChange();
                const previewOff = byId('wb-cal-source-preview').textContent;
                let dropped = false;
                const pickEv = {target: {files: [mkFile('pick.xplane.pb', [3, 4])]}};
                window.wbOnPickCalibration(pickEv);
                const dropEv = {
                  preventDefault: () => { dropped = true; },
                  dataTransfer: {files: [mkFile('drop.xplane.pb', [5, 6])]},
                };
                window.wbOnDropCalibration(dropEv);
                await flush();
                const calBodies = state.requests
                  .filter((r) => r.route === '/api/calibrate')
                  .map((r) => r.body);
                return { s0, w0, s1, w1, previewOn, previewOff, dropped, calBodies };
            """,
        },
        {
            "name": "cal_upload_preserves_custom_b_and_swap",
            "seed": seed,
            "domMeta": q_meta,
            "args": {"priorB64": b64_prior, "calB64": b64_cal, "calSeed": cal_seed},
            "fetchFnJs": """
                const cs = state.calSeed;
                if (route === '/api/calibrate') {
                  state.cal = true;
                  return {
                    measurements_source: cs.measurements_source,
                    regimes: cs.regimes,
                    regime_evals: cs.regime_evals,
                  };
                }
                if (route === '/api/phase_map') return cs.phase_map;
                return Number(body.batch) === 64
                  ? (state.cal ? state._calB64 : state._priorB64)
                  : cs.regime_evals[1];
            """,
            "code": """
                state._priorB64 = args.priorB64;
                state._calB64 = args.calB64;
                state.calSeed = args.calSeed;
                const flush = async () => {
                  for (let i = 0; i < 8; i++) await Promise.resolve();
                };
                window.wbPinRegime(0, 'A');
                byId('ctl-batch').value = '64'; window.wbOnControl(); await flush();
                window.wbPinRegime(1, 'B'); window.wbSwapAB();
                window.wbSetStageTab('phase'); await flush();
                await window.wbUploadCalibrationFile(mkFile('cal.xplane.pb', [1, 2]));
                await flush();
                window.wbSwapAB();
                const mapN = state.requests.filter(
                  (r) => r.route === '/api/phase_map'
                ).length;
                return {
                  batchLbl: byId('lbl-batch').textContent,
                  kpiFloor: byId('wb-kpi-floor').textContent,
                  mapReqs: mapN,
                };
            """,
        },
    ]


def _build_p3_js_cases(
    monkeypatch: pytest.MonkeyPatch, qwen_bundle: BundleT, kimi_bundle: BundleT
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Build Phase-3 execution/host-table/tombstone and `kimi-k3` JS batch cases."""
    _, chip, _, _, _ = qwen_bundle
    _, _, k_sw, k_html, k_seed = kimi_bundle
    k_meta = extract_html_dom_metadata(k_html)
    pcie_t = build_engram_host_table(
        name="pcie_engram",
        layers=(1,),
        table_bytes_total=PCIE_TABLE_BYTES,
        h2d_bytes_per_token=PCIE_H2D_BPT,
    )
    extra_t = build_engram_host_table(
        name="extra_tbl", layers=(2,), table_bytes_total=GB2
    )
    p3_prof = dataclasses.replace(
        build_host_table_profile(
            "p3-js-exec",
            ced_boundary=20,
            sparse_attn=make_sparse_spec(
                "csa",
                window_tokens=CTX_128,
                window_bytes_per_token=1024.0,
                select_tokens=MIN_GRID_512,
            ),
            host_tables=(pcie_t, extra_t),
        ),
        kv_dtype="turboquant_4bit_nc",
    )
    p3_wl = make_workload(
        execution="ced",
        host_table_hbm_overrides=(("extra_tbl", True),),
        kv_page_size=constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0],
    )
    p3_sw = advisor.advise_regimes(
        p3_prof,
        chip,
        options=advisor.RegimeSweepOptions(tp=TP_8, dp=1, base_workload=p3_wl),
    )
    p3_html = workbench.render_workbench_html(p3_prof, chip, p3_sw, mode="live")
    p3_seed, p3_meta = (
        extract_workbench_seed(p3_html),
        extract_html_dom_metadata(p3_html),
    )

    tomb_prof, _ = _make_ple_csa_profile(monkeypatch, "js-tomb-prof")
    preset_sw = advisor.advise_regimes(tomb_prof, chip)
    preset_html = workbench.render_workbench_html(
        tomb_prof, chip, preset_sw, mode="live"
    )
    preset_seed, preset_meta = (
        extract_workbench_seed(preset_html),
        extract_html_dom_metadata(preset_html),
    )
    preset_pre = next(
        i
        for i, r in enumerate(expect_list(preset_seed["regimes"]))
        if expect_dict(r).get("phase") == "prefill"
    )
    preset_dec = next(
        i
        for i, r in enumerate(expect_list(preset_seed["regimes"]))
        if expect_dict(r).get("phase") == "decode"
    )
    tomb_sw = advisor.advise_regimes(
        tomb_prof,
        chip,
        options=advisor.RegimeSweepOptions(
            base_workload=make_workload(
                execution="ced", host_table_hbm_overrides=(("ple_tbl", True),)
            )
        ),
    )
    tomb_html = workbench.render_workbench_html(tomb_prof, chip, tomb_sw, mode="live")
    tomb_seed, tomb_meta = (
        extract_workbench_seed(tomb_html),
        extract_html_dom_metadata(tomb_html),
    )
    tomb_pre = next(
        i
        for i, r in enumerate(expect_list(tomb_seed["regimes"]))
        if expect_dict(r).get("phase") == "prefill"
    )
    empty_tomb_seed: dict[str, object] = {**tomb_seed, "regimes": []}
    preset_c0 = expect_dict(
        expect_list(expect_dict(preset_seed["phase_map"])["cells"])[0]
    )
    pm_tok, pm_ctx = preset_c0["tokens"], preset_c0["context"]
    k_chunk_idx = next(
        i
        for i, r in enumerate(expect_list(k_seed["regimes"]))
        if str(expect_dict(r).get("label", "")).startswith("Chunked Prefill")
    )

    cases: list[dict[str, object]] = [
        {
            "name": "phase3_exec_host_table_pcie_and_page_size",
            "seed": p3_seed,
            "domMeta": p3_meta,
            "routes": {
                "/api/advise": p3_seed["default_eval"],
                "/api/phase_map": p3_seed["phase_map"],
            },
            "code": f"""
                window.wbPinRegime(0, 'A');
                const pin = {{
                  exec: byId('ctl-execution').value,
                  page: byId('ctl-kv-page-size').value,
                  t1: byId('ctl-host-table-pcie_engram').value,
                  t2: byId('ctl-host-table-extra_tbl').value,
                }};
                byId('ctl-execution').value = 'full';
                byId('ctl-kv-page-size').value =
                  '{constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[-1]}';
                byId('ctl-host-table-pcie_engram').value = 'true';
                window.wbOnControl();
                const advP = state.requests.filter((r) => r.route === '/api/advise');
                return {{
                  pin,
                  posted: advP.slice(-1)[0].body,
                  bindTxt: byId('wb-kpi-bind').textContent,
                  bindCls: byId('wb-kpi-bind').className,
                  drawer: byId('wb-deriv-drawer').innerHTML,
                }};
            """,
        },
        {
            "name": "tombstones_phase_switch_and_kimi_layout",
            "seed": preset_seed,
            "domMeta": preset_meta,
            "routes": {
                "/api/advise": preset_seed["default_eval"],
                "/api/phase_map": preset_seed["phase_map"],
            },
            "code": f"""
                const lastAdv = () =>
                  state.requests.filter(
                    (r) => r.route === '/api/advise'
                  ).slice(-1)[0].body;
                window.wbPinRegime({preset_pre}, 'A');
                byId('ctl-phase').value = 'decode'; window.wbOnPhaseChange();
                const decReset = {{
                  body: lastAdv(),
                  execVal: byId('ctl-execution').value,
                  execLbl: byId('lbl-execution').textContent,
                  pleVal: byId('ctl-host-table-ple_tbl').value,
                }};
                byId('ctl-execution').value = 'ced';
                byId('ctl-host-table-ple_tbl').value = 'false';
                window.wbOnControl();
                const decCustom = lastAdv();
                window.wbPinRegime({preset_dec}, 'A');
                byId('ctl-phase').value = 'prefill'; window.wbOnPhaseChange();
                const preSwitch = {{
                  body: lastAdv(),
                  execVal: byId('ctl-execution').value,
                  pleVal: byId('ctl-host-table-ple_tbl').value,
                }};
                return {{ decReset, decCustom, preSwitch }};
            """,
        },
        {
            "name": "phase_map_cell_override_reset",
            "seed": {**preset_seed, "mode": "static"},
            "domMeta": preset_meta,
            "code": f"""
                const hostNodesCount = document.querySelectorAll(
                  '[data-host-table]'
                ).length;
                window.wbPinRegime({preset_pre}, 'A');
                const prePle = byId('ctl-host-table-ple_tbl').value;
                window.wbSetStageTab('phase');
                window.wbSelectPhaseCell({pm_tok}, {pm_ctx});
                return {{
                  hostNodesCount,
                  prePle,
                  phase: byId('ctl-phase').value,
                  pleVal: byId('ctl-host-table-ple_tbl').value,
                  pleLbl: document.querySelectorAll(
                    '[data-host-table-lbl]'
                  )[0].textContent,
                }};
            """,
        },
        {
            "name": "cli_tombstone_emit",
            "seed": tomb_seed,
            "domMeta": tomb_meta,
            "routes": {
                "/api/advise": tomb_seed["default_eval"],
                "/api/phase_map": tomb_seed["phase_map"],
            },
            "code": f"""
                const lastAdv = () =>
                  state.requests.filter(
                    (r) => r.route === '/api/advise'
                  ).slice(-1)[0].body;
                window.wbPinRegime({tomb_pre}, 'A');
                byId('ctl-host-table-ple_tbl').value = '';
                window.wbOnControl();
                return {{ tombBody: lastAdv() }};
            """,
        },
        {
            "name": "empty_regimes_reset",
            "seed": empty_tomb_seed,
            "domMeta": tomb_meta,
            "routes": {
                "/api/advise": tomb_seed["default_eval"],
                "/api/phase_map": tomb_seed["phase_map"],
            },
            "code": """
                window.wbResetSliders();
                return state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
            """,
        },
        {
            "name": "kimi_phase_switch_defaults",
            "seed": k_seed,
            "domMeta": k_meta,
            "routes": {
                "/api/advise": k_seed["default_eval"],
                "/api/phase_map": k_seed["phase_map"],
            },
            "code": f"""
                window.wbPinRegime({k_chunk_idx}, 'A');
                byId('ctl-phase').value = 'decode'; window.wbOnPhaseChange();
                const adv = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                return {{ tp: adv.tp, dcp: adv.dcp, pcp: adv.pcp }};
            """,
        },
    ]
    dec_k = k_sw.parallelism
    return cases, {"tp": dec_k.tp, "dcp": dec_k.dcp, "pcp": dec_k.pcp}


def _assert_core_js_outputs(out: dict[str, object]) -> None:
    """Assert core DOM, confidence badge, warning banner, and handler outputs."""
    c1 = expect_dict(out["pin_controls_and_7_window_handlers"])
    assert c1["pinReq"] == 0
    assert c1["auditActive"] is True
    assert c1["mapHasSvg"] is True
    assert c1["clipLen"] == 1
    assert c1["themeOn"] is True
    assert c1["drActive"] == ["zero_floor"]
    assert "#EF4444" in str(c1["lgSvg"])
    assert "[INFEASIBLE:" in str(c1["lgSvg"])
    assert "[OVERFLOW]" not in str(c1["lgSvg"])
    assert (c1["verifyMin"], c1["afterMixedMin"], c1["afterMixedVal"]) == (
        "2",
        "1",
        "1",
    )
    assert expect_dict(c1["mixedBody"])["chunk_size"] == 1

    c2 = expect_dict(out["pass_pluralization_pp8_oom_and_fmtctx"])
    assert "1 pass)" in str(c2["sArena"])
    assert "1 passes" not in str(c2["sArena"])
    assert "passes)" in str(c2["mArena"])
    assert "passes<" in str(c2["mTime"])
    assert "VMEM" not in str(c2["mArena"])
    assert c2["ctx512"] == "512"
    assert "(1-stage)" in str(c2["ppFloor"])
    assert c2["oomPill"] == "HBM OOM"

    c3 = expect_dict(out["confidence_flags_stamp_pick_and_drop"])
    assert "validated_end_to_end" in str(c3["s0"])
    assert "prov-tag-MEASURED" in str(c3["s0"])
    assert "core_limits_pinned" not in str(c3["w0"])
    assert "Physical HBM OOM" in str(c3["w1"])
    assert "bounded" in str(c3["s1"])
    assert "TP2 x DP4 x EP8" in str(c3["previewOn"])
    assert "Tag off: launch-gap/collective calibration only" in str(c3["previewOff"])
    assert c3["dropped"] is True
    cal_bodies = [expect_dict(item) for item in expect_list(c3["calBodies"])]
    assert len(cal_bodies) == EXPECTED_CAL_REQUESTS
    raw_on, precal_body, raw_off = cal_bodies[0], cal_bodies[1], cal_bodies[2]
    assert raw_on["filename"] == "raw.xplane.pb"
    assert "batch" in raw_on
    assert "tp" in raw_on
    assert raw_on["scope"] == "per_op"
    assert sorted(precal_body.keys()) == ["content_base64", "filename"]
    assert "batch" not in raw_off
    assert sorted(raw_off.keys()) == ["content_base64", "filename"]

    c4 = expect_dict(out["cal_upload_preserves_custom_b_and_swap"])
    assert c4["batchLbl"] == "64"
    assert float(str(c4["kpiFloor"]).split()[0]) > 1.0
    assert int(cast("int", c4["mapReqs"])) >= MIN_PHASE_MAP_REQS


def _assert_p3_js_outputs(out: dict[str, object], dec_k: dict[str, object]) -> None:
    """Assert Phase-3 execution, host-table, tombstone, and phase-switch outputs."""
    c5 = expect_dict(out["phase3_exec_host_table_pcie_and_page_size"])
    pin5 = expect_dict(c5["pin"])
    assert pin5["exec"] == "ced"
    assert pin5["page"] == str(constants.TURBOQUANT_SUPPORTED_PAGE_SIZES[0])
    assert pin5["t2"] == "true"
    post5 = expect_dict(c5["posted"])
    assert post5["execution"] == "full"
    assert post5["host_table_hbm_overrides"] == {"pcie_engram": True, "extra_tbl": True}
    assert c5["bindTxt"] == "pcie"
    assert "badge-bind-pcie" in str(c5["bindCls"])
    assert "pcie (PCIe H2D)" in str(c5["drawer"])

    c6 = expect_dict(out["tombstones_phase_switch_and_kimi_layout"])
    dr6 = expect_dict(c6["decReset"])
    assert expect_dict(dr6["body"])["execution"] is None
    assert expect_dict(dr6["body"])["host_table_hbm_overrides"] is None
    assert dr6["execLbl"] == "full"
    assert dr6["pleVal"] == ""
    assert expect_dict(c6["decCustom"])["execution"] == "ced"
    assert expect_dict(c6["decCustom"])["host_table_hbm_overrides"] == {
        "ple_tbl": False
    }
    assert expect_dict(expect_dict(c6["preSwitch"])["body"])["execution"] is None
    pm_rst = expect_dict(out["phase_map_cell_override_reset"])
    assert int(cast("int", pm_rst["hostNodesCount"])) >= 1
    assert pm_rst["prePle"] == "false"
    assert pm_rst["phase"] == "decode"
    assert pm_rst["pleVal"] == ""
    assert pm_rst["pleLbl"] == "default"
    c6t = expect_dict(out["cli_tombstone_emit"])
    assert expect_dict(c6t["tombBody"])["host_table_hbm_overrides"] == {"ple_tbl": None}
    c6r = expect_dict(out["empty_regimes_reset"])
    assert c6r["host_table_hbm_overrides"] == {"ple_tbl": True}

    c7 = expect_dict(out["kimi_phase_switch_defaults"])
    assert (c7["tp"], c7["dcp"], c7["pcp"]) == (dec_k["tp"], dec_k["dcp"], dec_k["pcp"])


def test_workbench_js_batched_dom_interactions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    qwen_bundle: BundleT,
    kimi_bundle: BundleT,
) -> None:
    """Execute interactive DOM, execution/host-table overrides, and JS handlers."""
    require_js_runtime()
    core_cases = _build_core_js_cases(tmp_path, qwen_bundle)
    p3_cases, dec_k = _build_p3_js_cases(monkeypatch, qwen_bundle, kimi_bundle)
    out = run_workbench_js_batch(tmp_path, [*core_cases, *p3_cases])
    _assert_core_js_outputs(out)
    _assert_p3_js_outputs(out, dec_k)


def test_workbench_extreme_edge_fixtures() -> None:
    """Verify seed schema, edge fixtures, tombstones, and null prior handling."""
    profile, chip_spec, ced_par, hbm_sweep, tombstone_sweep = build_override_sweep_pair(
        "wb-edge-override-pair"
    )
    hbm_with_base = dataclasses.replace(
        hbm_sweep,
        base_execution=ced_par.execution,
        base_host_table_hbm_overrides=ced_par.host_table_hbm_overrides,
    )
    hbm_seed = extract_workbench_seed(
        workbench.render_workbench_html(profile, chip_spec, hbm_with_base, mode="live")
    )
    hbm_axes = expect_dict(hbm_seed["layout_axes"])
    assert "control_schema" in hbm_seed
    assert hbm_axes["base_execution"] == ced_par.execution
    assert hbm_axes["base_host_table_hbm_overrides"] == {"engram_l1": True}

    tomb_with_base = dataclasses.replace(
        tombstone_sweep, base_host_table_hbm_overrides=()
    )
    tomb_seed = extract_workbench_seed(
        workbench.render_workbench_html(profile, chip_spec, tomb_with_base, mode="live")
    )
    assert expect_dict(tomb_seed["layout_axes"])["base_host_table_hbm_overrides"] == {}

    wl_null = specs.workload_spec_from_mapping(
        make_workload().to_dict() | {"op_overhead_us": None}
    )
    assert wl_null.op_overhead_us is None


def test_phase_layout_resolution_and_saturation_schedule_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify same-mesh decode/sat collision, explicit-base fallback, and sat match."""
    chip = advisor.resolve_chip_spec("tpu7x")
    prof, base_preset = _make_ple_csa_profile(monkeypatch, "phase-sat-prof")
    expected_spec = 5
    same_mesh_dec = dataclasses.replace(base_preset.decode, spec_tokens=expected_spec)
    same_mesh_sat = dataclasses.replace(base_preset.decode, spec_tokens=0)
    colocated_preset = models.DeploymentPreset(
        decode=same_mesh_dec,
        prefill=base_preset.prefill,
        saturation=same_mesh_sat,
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, prof.name: colocated_preset}),
    )
    coloc_sw = advisor.advise_regimes(prof, chip)
    coloc_seed = workbench.build_workbench_seed(prof, chip, coloc_sw, mode="live")
    assert (
        expect_dict(expect_dict(coloc_seed["phase_layouts"])["decode"])["spec_tokens"]
        == expected_spec
    )
    assert (
        regimes.resolve_unoverridden_phase_layout(
            coloc_sw, "decode", profile=prof
        ).spec_tokens
        == expected_spec
    )

    exp_lay = advisor.ParallelLayout(tp=1, dp=TP_8, ep=TP_8, execution="ced")
    base_full = specs.WorkloadSpec(execution="full")
    ced_sw = advisor.advise_regimes(
        prof,
        chip,
        options=advisor.RegimeSweepOptions(
            deployment_preset=False, layout=exp_lay, base_workload=base_full
        ),
    )
    assert (
        regimes.resolve_unoverridden_phase_layout(
            ced_sw, "decode", profile=prof, base_workload=base_full
        ).execution
        == "ced"
    )
    ced_state = _WorkbenchServerState(prof, chip, base_workload=base_full)
    ced_state.sweep = ced_sw
    _, adv_resp = _dispatch_post_route(
        ced_state, "/api/advise", {"phase": "decode", "execution": None}
    )
    assert expect_dict(adv_resp["report"])["execution"] == "ced"

    dec_tp8 = advisor.ParallelLayout(
        tp=TP_8, ep=TP_8, dp=1, execution="full", host_table_hbm_overrides=()
    )
    sat_dp8 = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="ced",
        host_table_hbm_overrides=(("ple_tbl", False),),
    )
    sat_preset = models.DeploymentPreset(
        decode=dec_tp8, prefill=base_preset.prefill, saturation=sat_dp8
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, prof.name: sat_preset}),
    )
    sw_sat = advisor.advise_regimes(prof, chip)
    assert sw_sat.saturation_parallelism is not None
    sat_p = sw_sat.saturation_parallelism
    sat_wl = specs.WorkloadSpec(
        phase="decode",
        batch=constants.SATURATION_BASE_BATCH,
        tp=sat_p.tp,
        ep=sat_p.ep,
        dp=sat_p.dp,
        pp=sat_p.pp,
        dcp=sat_p.dcp,
        pcp=sat_p.pcp,
        layout_execution="ced",
        layout_host_table_hbm_overrides=(("ple_tbl", False),),
    )
    assert _matches_startup_bucket_schedule(sat_wl, sw_sat)
    assert not _matches_startup_bucket_schedule(
        dataclasses.replace(sat_wl, execution="full"), sw_sat
    )


def test_workbench_live_phase_cell_preserves_layout_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live `wbSelectPhaseCell` keeps layout defaults over phase-map requests."""
    require_js_runtime()
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    ple_prof, _ = _make_ple_csa_profile(
        monkeypatch, "js-live-ple-prof", tables=("ple",)
    )
    ple_sw = advisor.advise_regimes(ple_prof, chip)
    ple_html = workbench.render_workbench_html(ple_prof, chip, ple_sw, mode="live")
    ple_seed, ple_meta = (
        extract_workbench_seed(ple_html),
        extract_html_dom_metadata(ple_html),
    )

    ced_prof, _ = _make_ple_csa_profile(
        monkeypatch, "js-live-ced-prof", tables=(), decode_execution="ced"
    )
    ced_sw = advisor.advise_regimes(ced_prof, chip)
    ced_html = workbench.render_workbench_html(ced_prof, chip, ced_sw, mode="live")
    ced_seed, ced_meta = (
        extract_workbench_seed(ced_html),
        extract_html_dom_metadata(ced_html),
    )

    cases: list[dict[str, object]] = [
        {
            "name": "live_phase_cell_host_table_request_no_poison",
            "seed": ple_seed,
            "domMeta": ple_meta,
            "routes": {
                "/api/advise": ple_seed["default_eval"],
                "/api/phase_map": ple_seed["phase_map"],
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 8; i++) await Promise.resolve();
                }};
                byId('ctl-host-table-ple').value = 'false';
                window.wbSetStageTab('phase');
                await flush();
                byId('ctl-host-table-ple').value = '';
                window.wbSelectPhaseCell({B_DEF}, {CTX_4K});
                await flush();
                const pmReq = state.requests.find((r) => r.route === '/api/phase_map');
                const advReq = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0];
                return {{
                  pmOverrides: pmReq.body.host_table_hbm_overrides,
                  pleVal: byId('ctl-host-table-ple').value,
                  pleLbl: document.querySelectorAll(
                    '[data-host-table-lbl]'
                  )[0].textContent,
                  advOverrides: advReq.body.host_table_hbm_overrides,
                }};
            """,
        },
        {
            "name": "live_phase_cell_execution_request_no_poison",
            "seed": ced_seed,
            "domMeta": ced_meta,
            "routes": {
                "/api/advise": ced_seed["default_eval"],
                "/api/phase_map": ced_seed["phase_map"],
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 8; i++) await Promise.resolve();
                }};
                byId('ctl-execution').value = 'full';
                window.wbSetStageTab('phase');
                await flush();
                window.wbSelectPhaseCell({B_DEF}, {CTX_4K});
                await flush();
                byId('ctl-execution').value = '';
                window.wbOnControl();
                await flush();
                const pmReq = state.requests.find((r) => r.route === '/api/phase_map');
                const advReq = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0];
                return {{
                  pmExec: pmReq.body.execution,
                  execLbl: byId('lbl-execution').textContent,
                  advExec: advReq.body.execution,
                }};
            """,
        },
    ]
    out = run_workbench_js_batch(tmp_path, cases)
    ple_res = expect_dict(out["live_phase_cell_host_table_request_no_poison"])
    ced_res = expect_dict(out["live_phase_cell_execution_request_no_poison"])
    assert {"ple": ple_res, "ced": ced_res} == {
        "ple": {
            "pmOverrides": {"ple": False},
            "pleVal": "",
            "pleLbl": "default",
            "advOverrides": None,
        },
        "ced": {
            "pmExec": "full",
            "execLbl": "ced",
            "advExec": None,
        },
    }


def test_require_js_runtime_skips_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `require_js_runtime` raises `pytest.skip.Exception` when absent."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(pytest.skip.Exception, match="no JS runtime"):
        require_js_runtime()


def test_prefill_phase_map_resets_prefix_hit_and_handles_ced_all_presets(
    monkeypatch: pytest.MonkeyPatch, qwen_bundle: BundleT
) -> None:
    """Verify prefill reference resets hit rate, clamps ISL, and handles CED."""
    q_prof, q_chip, q_sw, _, _ = qwen_bundle
    pre_ref = regimes.sweep_reference_workload(q_sw, phase="prefill")
    assert pre_ref.prefix_hit_rate == 0.0
    dec_ref = regimes.sweep_reference_workload(q_sw, phase="decode")
    assert dec_ref.batch == specs.align_batch_to_dp(
        constants.RECOMMEND_DEFAULT_BATCH, max(1, q_sw.parallelism.dp)
    )
    assert dec_ref.prefix_hit_rate == 0.0

    hit_rate_half = 0.5
    hit_sw = advisor.advise_regimes(
        q_prof,
        q_chip,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(prefix_hit_rate=hit_rate_half)
        ),
    )
    hit_ref_entry = regimes.find_reference_regime(hit_sw.regimes)
    assert hit_ref_entry is not None
    assert hit_ref_entry.workload["prefix_hit_rate"] == pytest.approx(hit_rate_half)
    assert regimes.sweep_reference_workload(
        hit_sw, phase="prefill"
    ).prefix_hit_rate == (0.0)
    assert regimes.sweep_reference_workload(hit_sw, phase="decode").prefix_hit_rate == (
        0.0
    )

    for phase_name in ("decode", "verify"):
        pmap = regimes.build_phase_map_payload(
            q_prof,
            q_chip,
            q_sw,
            options=regimes.PhaseMapOptions(phase=phase_name),
        )
        for cell_raw in expect_list(pmap["cells"]):
            cell = expect_dict(cell_raw)
            assert int(cast("int", cell["isl"])) <= int(cast("int", cell["context"]))

    ced_prof, _ = _make_ple_csa_profile(
        monkeypatch, "pm-ced-edge-prof", tables=(), decode_execution="ced"
    )
    ced_prof = dataclasses.replace(
        ced_prof,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=CED_WINDOW_2048,
            window_bytes_per_token=1024.0,
            select_tokens=MIN_GRID_512,
        ),
    )
    ced_sw = advisor.advise_regimes(
        ced_prof,
        q_chip,
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    ced_base = dataclasses.replace(
        regimes.sweep_reference_workload(ced_sw, phase="prefill"),
        execution="ced",
    )
    ced_pmap = regimes.build_phase_map_payload(
        ced_prof,
        q_chip,
        ced_sw,
        options=regimes.PhaseMapOptions(phase="prefill", base_workload=ced_base),
    )
    ced_cells = [expect_dict(c) for c in expect_list(ced_pmap["cells"])]
    low_cells = [c for c in ced_cells if int(cast("int", c["isl"])) <= CED_WINDOW_2048]
    high_cells = [c for c in ced_cells if int(cast("int", c["isl"])) > CED_WINDOW_2048]
    assert low_cells
    assert high_cells
    for cell in low_cells:
        assert cell["valid"] is False
        assert cell["recommended_scope"] == "invalid"
        assert bool(cell["error"])
        assert str(cell["verdict"]).startswith("invalid_config(")
    for cell in high_cells:
        assert cell["valid"] is True
        assert cell["recommended_scope"] != "invalid"

    for model_slug in sorted(advisor.MODEL_PRESETS):
        m_prof = advisor.resolve_model_profile(model_slug)
        m_sw = advisor.advise_regimes(m_prof, q_chip)
        m_pm = regimes.build_phase_map_payload(
            m_prof,
            q_chip,
            m_sw,
            options=regimes.PhaseMapOptions(phase="prefill"),
        )
        assert expect_list(m_pm["cells"])


def test_serve_rejects_overflow_numbers_as_http_400_and_checks_cal_pp(
    live_qwen_server: tuple[str, int],
) -> None:
    """Verify oversized numeric POST fields and invalid `source.pp` return HTTP 400."""
    host, port = live_qwen_server
    huge_int = "1" + "0" * OVERFLOW_EXP
    overflow_bodies = (
        f'{{"batch": {huge_int}}}',
        f'{{"op_overhead_us": {huge_int}}}',
        f'{{"op_overhead_us": {OVERFLOW_FLOAT_STR}}}',
        '{"op_overhead_us": 1e400}',
        f'{{"vmem_budget_mib": {huge_int}}}',
        '{"isl": 10000000000}',
        f'{{"kv_split": {huge_int}}}',
        '{"host_head_fused_us": 1e13}',
        f'{{"eta_hbm": {huge_int}}}',
    )
    for route in ("/api/advise", "/api/phase_map"):
        for raw_json in overflow_bodies:
            req = (
                f"POST {route} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(raw_json)}\r\n"
                f"Connection: close\r\n\r\n{raw_json}"
            )
            st, resp_txt = send_raw_http_bytes(host, port, req.encode("ascii"))
            assert st == HTTP_BAD_REQUEST
            assert "error" in expect_dict(json.loads(resp_txt))

    q_prof = advisor.resolve_model_profile(QWEN)
    bad_pp_doc = {
        "schema": constants.MEASUREMENTS_SCHEMA,
        "source": {
            "kind": "xplane",
            "file": "bad_pp.xplane.pb",
            "chip": CHIP_TPU7X,
            "model": QWEN,
            "phase": "decode",
            "batch": B_DEF,
            "tp": TP_8,
            "ep": TP_8,
            "pp": q_prof.num_layers + 1,
            "dcp": 1,
            "pcp": 1,
            "scope": "per_op",
        },
        "step_time_us": {"p50": 1200.0, "n": 5},
    }
    st_pp, body_pp = post_json(
        host,
        port,
        "/api/calibrate",
        {"filename": "bad_pp.json", "content_base64": _json_b64(bad_pp_doc)},
    )
    assert st_pp == HTTP_BAD_REQUEST
    assert "error" in body_pp


def test_workbench_seed_base_moe_mode_and_preset_exclusion(
    qwen_bundle: BundleT,
) -> None:
    """Verify seed `base_moe_mode` preserves user overrides and ignores presets."""
    q_prof, q_chip, q_sw, _, q_seed = qwen_bundle
    assert q_seed["base_moe_mode"] is None
    assert q_seed["base_moe_mode_explicit"] is False

    for prefix in ("Preset Prefill Window", "Spec Verify Saturated"):
        row = next(r for r in q_sw.regimes if r.label.startswith(prefix))
        for cand_row in (row, dataclasses.replace(row, label="Renamed Custom Row")):
            synth_sw = dataclasses.replace(q_sw, regimes=(cand_row,))
            synth_seed = workbench.build_workbench_seed(q_prof, q_chip, synth_sw)
            assert synth_seed["base_moe_mode"] is None
            assert synth_seed["base_moe_mode_explicit"] is False

    hbm_sw = advisor.advise_regimes(
        q_prof,
        q_chip,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                moe_mode="grouped_in_hbm", moe_mode_explicit=True
            )
        ),
    )
    hbm_seed = workbench.build_workbench_seed(q_prof, q_chip, hbm_sw)
    assert hbm_seed["base_moe_mode"] == "grouped_in_hbm"
    assert hbm_seed["base_moe_mode_explicit"] is True

    hbm_ref_row = specs.find_reference_regime(hbm_sw.regimes)
    assert hbm_ref_row is not None
    assert hbm_ref_row.workload["moe_mode"] == "grouped_in_hbm"
    assert hbm_ref_row.workload["moe_mode_explicit"] is True
    non_explicit_row = next(
        r for r in q_sw.regimes if not r.workload.get("moe_mode_explicit")
    )
    mixed_sw = dataclasses.replace(hbm_sw, regimes=(hbm_ref_row, non_explicit_row))
    mixed_seed = workbench.build_workbench_seed(q_prof, q_chip, mixed_sw)
    assert mixed_seed["base_moe_mode"] is None
    assert mixed_seed["base_moe_mode_explicit"] is False


def test_workbench_js_sequence_guard_littles_dp_and_vmem_headroom_warning(
    tmp_path: Path, qwen_bundle: BundleT
) -> None:
    """Verify sequence guards, auto MoE reset, VMEM warning, Little's DP, ISL, cells."""
    require_js_runtime()
    q_prof, q_chip, _q_sw, q_html, q_seed = qwen_bundle
    q_meta = extract_html_dom_metadata(q_html)

    base_eval = expect_dict(q_seed["default_eval"])
    base_rep = dict(expect_dict(base_eval["report"]))
    stale_eval: dict[str, object] = {
        **base_eval,
        "report": {
            **base_rep,
            "recommended_scope": "per_op",
            "verdict": "separate_likely",
            "scopes": [
                {
                    **expect_dict(s),
                    "step_bound_us": 9999.9,
                    "step_achievable_us": 9999.9,
                }
                for s in expect_list(base_rep["scopes"])
            ],
        },
    }
    fresh_eval: dict[str, object] = {
        **base_eval,
        "report": {
            **base_rep,
            "recommended_scope": "whole_step",
            "verdict": "megakernel_likely",
            "scopes": [
                {
                    **expect_dict(s),
                    "step_bound_us": 123.4,
                    "step_achievable_us": 123.4,
                }
                for s in expect_list(base_rep["scopes"])
            ],
        },
    }
    pm_base = expect_dict(q_seed["phase_map"])
    stale_pm: dict[str, object] = {
        **pm_base,
        "cells": [
            {**expect_dict(c), "recommended_scope": "per_op"}
            for c in expect_list(pm_base["cells"])
        ],
    }
    fresh_pm: dict[str, object] = {
        **pm_base,
        "cells": [
            {**expect_dict(c), "recommended_scope": "whole_step"}
            for c in expect_list(pm_base["cells"])
        ],
    }

    chunk_idx = next(
        i
        for i, r in enumerate(expect_list(q_seed["regimes"]))
        if str(expect_dict(r).get("label", "")).startswith("Chunked Prefill")
    )

    sw_vmem40 = advisor.advise_regimes(
        q_prof,
        q_chip,
        options=advisor.RegimeSweepOptions(
            base_workload=make_workload(vmem_budget_mib=VMEM_CUSTOM_40)
        ),
    )
    html_vmem40 = workbench.render_workbench_html(
        q_prof, q_chip, sw_vmem40, mode="live"
    )
    seed_vmem40: dict[str, object] = {
        **extract_workbench_seed(html_vmem40),
        "regimes": [],
    }
    meta_vmem40 = extract_html_dom_metadata(html_vmem40)

    inv_pm_cell: dict[str, object] = {
        "tokens": MIN_GRID_512,
        "context": CTX_1024,
        "effective_context": CTX_1024,
        "active_tokens": MIN_GRID_512,
        "batch": 1,
        "isl": CTX_1024,
        "chunk_size": MIN_GRID_512,
        "spec_tokens": 0,
        "recommended_scope": "invalid",
        "core_ready_scope": "per_op",
        "core_support": "baseline",
        "core_blockers": [],
        "hbm_fits": False,
        "valid": False,
        "error": "zero CED savings on synthetic",
        "verdict": "invalid_config(ced_without_row_reduction)",
    }
    inv_pm_valid_flag_cell: dict[str, object] = {
        "tokens": CTX_1024,
        "context": CTX_1024,
        "effective_context": CTX_1024,
        "active_tokens": CTX_1024,
        "batch": 1,
        "isl": CTX_1024,
        "chunk_size": CTX_1024,
        "spec_tokens": 0,
        "recommended_scope": "invalid",
        "core_ready_scope": "per_op",
        "core_support": "baseline",
        "core_blockers": [],
        "hbm_fits": True,
        "valid": False,
        "error": "bad cell",
        "verdict": "per_op",
    }
    inv_pm: dict[str, object] = {
        **pm_base,
        "phase": "prefill",
        "token_grid": [MIN_GRID_512, CTX_1024],
        "context_grid": [CTX_1024],
        "cells": [inv_pm_cell, inv_pm_valid_flag_cell],
    }
    inv_seed: dict[str, object] = {**q_seed, "phase_map": inv_pm}

    cases: list[dict[str, object]] = [
        {
            "name": "sequence_guard_out_of_order",
            "seed": q_seed,
            "domMeta": q_meta,
            "args": {
                "staleEval": stale_eval,
                "freshEval": fresh_eval,
                "stalePm": stale_pm,
                "freshPm": fresh_pm,
            },
            "fetchFnJs": """
                state.advRes = state.advRes || [];
                state.pmRes = state.pmRes || [];
                if (route === '/api/advise') {
                  return new Promise((res) => { state.advRes.push(res); });
                }
                if (route === '/api/phase_map') {
                  return new Promise((res) => { state.pmRes.push(res); });
                }
                return {};
            """,
            "code": """
                const flush = async () => {
                  for (let i = 0; i < 12; i++) await Promise.resolve();
                };
                byId('ctl-batch').value = '32'; window.wbOnControl();
                byId('ctl-batch').value = '64'; window.wbOnControl();
                state.advRes[1](args.freshEval); await flush();
                state.advRes[0](args.staleEval); await flush();
                const pillAfter = byId('wb-verdict-pill').textContent;
                const floorAfter = byId('wb-kpi-floor').textContent;

                window.wbSetStageTab('phase');
                byId('ctl-batch').value = '16'; window.wbOnPhaseChange();
                state.pmRes[1](args.freshPm); await flush();
                state.pmRes[0](args.stalePm); await flush();
                const pmSvg = byId('wb-phase-map-svg').innerHTML;
                return { pillAfter, floorAfter, pmSvg };
            """,
        },
        {
            "name": "auto_moe_reset_vmem_warn_littles_and_isl_cap",
            "seed": q_seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": base_eval,
                "/api/phase_map": q_seed["phase_map"],
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 10; i++) await Promise.resolve();
                }};
                const lastAdv = () => state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;

                window.wbPinRegime({chunk_idx}, 'A');
                byId('ctl-phase').value = 'decode'; window.wbOnPhaseChange();
                await flush();
                const decFromPre = lastAdv();

                window.wbPinRegime(0, 'A');
                const warnEl = byId('wb-warn-banner');
                const warnBefore = warnEl.classList.contains('view-hidden');
                byId('ctl-vmem').value = '{VMEM_OVER_62}';
                window.wbOnControl();
                await flush();
                const warnText = warnEl.textContent;
                const warnHidden = warnEl.classList.contains('view-hidden');

                byId('ctl-dp').value = '{TP_8}';
                byId('ctl-out-tps').value = '{LITTLES_TPS_500}';
                byId('ctl-mean-tpot').value = '{LITTLES_TPOT_20}';
                window.wbApplyLittlesLaw();
                await flush();
                const littleBatch = byId('ctl-batch').value;
                const littleAdv = lastAdv();

                window.wbPinRegime(0, 'A');
                byId('ctl-context').value = '{CTX_1024}';
                window.wbOnControl();
                await flush();
                const cappedAdv = lastAdv();
                return {{
                  decMoeExp: decFromPre.moe_mode_explicit,
                  warnBefore,
                  warnText,
                  warnHidden,
                  littleBatch,
                  littleAdvBatch: littleAdv.batch,
                  cappedIsl: cappedAdv.isl,
                  cappedCtx: cappedAdv.context,
                }};
            """,
        },
        {
            "name": "empty_regimes_reset_preserves_vmem_override",
            "seed": seed_vmem40,
            "domMeta": meta_vmem40,
            "routes": {
                "/api/advise": seed_vmem40["default_eval"],
                "/api/phase_map": seed_vmem40["phase_map"],
            },
            "code": """
                window.wbResetSliders();
                return state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
            """,
        },
        {
            "name": "invalid_phase_map_cell_renders_cleanly",
            "seed": inv_seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": base_eval,
                "/api/phase_map": inv_pm,
            },
            "code": f"""
                const svgHtml = byId('wb-phase-map-svg').innerHTML;
                window.wbSelectPhaseCell({MIN_GRID_512}, {CTX_1024});
                return {{ svgHtml, batchVal: byId('ctl-batch').value }};
            """,
        },
    ]
    out = run_workbench_js_batch(tmp_path, cases)

    seq_res = expect_dict(out["sequence_guard_out_of_order"])
    assert seq_res["pillAfter"] == "WHOLE_STEP"
    assert str(seq_res["floorAfter"]).startswith("123.4")
    assert "Whole" in str(seq_res["pmSvg"])
    assert "Per-Op" not in str(seq_res["pmSvg"]).replace("Per-Op = per_op", "")

    ctl_res = expect_dict(out["auto_moe_reset_vmem_warn_littles_and_isl_cap"])
    assert ctl_res["decMoeExp"] is False
    assert ctl_res["warnBefore"] is True
    assert ctl_res["warnHidden"] is False
    assert "vmem_budget_above_core_fit" in str(ctl_res["warnText"])
    assert ctl_res["littleBatch"] == str(LITTLES_ALIGNED_16)
    assert ctl_res["littleAdvBatch"] == LITTLES_ALIGNED_16
    assert int(cast("int", ctl_res["cappedIsl"])) <= CTX_1024
    assert ctl_res["cappedCtx"] == CTX_1024

    rst_res = expect_dict(out["empty_regimes_reset_preserves_vmem_override"])
    assert rst_res["vmem_budget_mib"] == VMEM_CUSTOM_40

    inv_res = expect_dict(out["invalid_phase_map_cell_renders_cleanly"])
    inv_svg = str(inv_res["svgHtml"])
    assert inv_svg.count(">INV</text>") == len(
        inv_pm_cells := expect_list(inv_pm["cells"])
    )
    expected_inv_cells = 2
    assert len(inv_pm_cells) == expected_inv_cells
    assert "zero CED savings on synthetic" in inv_svg
    assert "error=bad cell" in inv_svg


def test_workbench_js_moe_mode_and_vmem_fit_budgets(
    tmp_path: Path, qwen_bundle: BundleT, kimi_bundle: BundleT
) -> None:
    """Verify VMEM fit budgets, sweep MoE preservation, and cross-phase resets."""
    require_js_runtime()
    q_prof, q_chip, _q_sw, q_html, q_seed = qwen_bundle
    q_meta = extract_html_dom_metadata(q_html)
    assert (
        q_seed["vmem_usable_mib"],
        q_seed["vmem_fit_budget_mib"],
    ) == (VMEM_USABLE_TPU7X, VMEM_FIT_56)

    v6e_chip = advisor.resolve_chip_spec("v6e")
    k_prof, _, _, _, _ = kimi_bundle
    k_v6e_sw = advisor.advise_regimes(k_prof, v6e_chip)
    k_v6e_seed = workbench.build_workbench_seed(k_prof, v6e_chip, k_v6e_sw)
    assert k_v6e_seed["vmem_usable_mib"] == VMEM_USABLE_V6E
    assert k_v6e_seed["vmem_fit_budget_mib"] == VMEM_FIT_V6E

    base_eval = expect_dict(q_seed["default_eval"])
    pre_win_idx = next(
        i
        for i, r in enumerate(expect_list(q_seed["regimes"]))
        if str(expect_dict(r).get("label", "")).startswith("Preset Prefill Window")
    )
    assert (
        expect_dict(
            expect_dict(expect_list(q_seed["regimes"])[pre_win_idx])["workload"]
        )["moe_mode_explicit"]
        is True
    )

    sw_grouped_hbm = advisor.advise_regimes(
        q_prof,
        q_chip,
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                moe_mode="grouped_in_hbm", moe_mode_explicit=True
            )
        ),
    )
    html_grouped_hbm = workbench.render_workbench_html(
        q_prof, q_chip, sw_grouped_hbm, mode="live"
    )
    seed_grouped_hbm = extract_workbench_seed(html_grouped_hbm)
    meta_grouped_hbm = extract_html_dom_metadata(html_grouped_hbm)
    assert seed_grouped_hbm["base_moe_mode"] == "grouped_in_hbm"
    assert seed_grouped_hbm["base_moe_mode_explicit"] is True
    hbm_pre_win_idx = next(
        i
        for i, r in enumerate(expect_list(seed_grouped_hbm["regimes"]))
        if str(expect_dict(r).get("label", "")).startswith("Preset Prefill Window")
    )
    seed_grouped_hbm_empty: dict[str, object] = {
        **seed_grouped_hbm,
        "regimes": [],
    }

    cases: list[dict[str, object]] = [
        {
            "name": "explicit_moe_preserved_and_cross_phase_reset_all_regimes",
            "seed": seed_grouped_hbm,
            "domMeta": meta_grouped_hbm,
            "routes": {
                "/api/advise": seed_grouped_hbm["default_eval"],
                "/api/phase_map": seed_grouped_hbm["phase_map"],
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 10; i++) await Promise.resolve();
                }};
                const lastAdv = () => state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                window.wbPinRegime(0, 'A');
                const curBatch = Number(byId('ctl-batch').value || 1);
                byId('ctl-batch').value = String(Math.max(2, curBatch * 2));
                window.wbOnControl();
                await flush();
                const samePhaseAuto = lastAdv();

                window.wbPinRegime(0, 'A');
                byId('ctl-phase').value = 'prefill';
                window.wbOnPhaseChange();
                await flush();
                const crossPhaseAuto = lastAdv();

                window.wbPinRegime(0, 'A');
                byId('ctl-phase').value = 'prefill';
                window.wbOnControl();
                await flush();
                const directPhaseAuto = lastAdv();

                window.wbPinRegime(0, 'A');
                byId('ctl-phase').value = 'prefill';
                window.wbSetDispatchRegime('compiled_xla');
                await flush();
                const directPhaseXla = lastAdv();

                window.wbPinRegime({hbm_pre_win_idx}, 'A');
                byId('ctl-phase').value = 'decode';
                window.wbOnPhaseChange();
                await flush();
                const presetToBase = lastAdv();

                return {{
                  sameMode: samePhaseAuto.moe_mode,
                  sameExp: samePhaseAuto.moe_mode_explicit,
                  crossMode: crossPhaseAuto.moe_mode,
                  crossExp: crossPhaseAuto.moe_mode_explicit,
                  dirAutoMode: directPhaseAuto.moe_mode,
                  dirAutoExp: directPhaseAuto.moe_mode_explicit,
                  dirXlaMode: directPhaseXla.moe_mode,
                  dirXlaExp: directPhaseXla.moe_mode_explicit,
                  presetMode: presetToBase.moe_mode,
                  presetExp: presetToBase.moe_mode_explicit,
                }};
            """,
        },
        {
            "name": "empty_regimes_reset_preserves_base_moe_mode",
            "seed": seed_grouped_hbm_empty,
            "domMeta": meta_grouped_hbm,
            "routes": {
                "/api/advise": seed_grouped_hbm["default_eval"],
                "/api/phase_map": seed_grouped_hbm["phase_map"],
            },
            "code": """
                window.wbResetSliders();
                return state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
            """,
        },
        {
            "name": "phase_moe_reset_compiled_xla_and_direct_phase_change",
            "seed": q_seed,
            "domMeta": q_meta,
            "routes": {
                "/api/advise": base_eval,
                "/api/phase_map": q_seed["phase_map"],
            },
            "code": f"""
                const flush = async () => {{
                  for (let i = 0; i < 10; i++) await Promise.resolve();
                }};
                const lastAdv = () => state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;

                window.wbPinRegime({pre_win_idx}, 'A');
                window.wbSetDispatchRegime('compiled_xla');
                await flush();
                byId('ctl-phase').value = 'decode';
                window.wbOnPhaseChange();
                await flush();
                const viaPhaseChangeXla = lastAdv();

                window.wbPinRegime({pre_win_idx}, 'A');
                window.wbSetDispatchRegime('compiled_xla');
                await flush();
                byId('ctl-phase').value = 'decode';
                window.wbOnControl();
                await flush();
                const viaDirectCtlXla = lastAdv();

                window.wbPinRegime({pre_win_idx}, 'A');
                window.wbSetDispatchRegime('auto');
                await flush();
                byId('ctl-phase').value = 'decode';
                window.wbOnControl();
                await flush();
                const viaDirectCtlAuto = lastAdv();

                return {{
                  xlaPhaseMode: viaPhaseChangeXla.moe_mode,
                  xlaPhaseExp: viaPhaseChangeXla.moe_mode_explicit,
                  xlaDirectMode: viaDirectCtlXla.moe_mode,
                  xlaDirectExp: viaDirectCtlXla.moe_mode_explicit,
                  autoDirectMode: viaDirectCtlAuto.moe_mode,
                  autoDirectExp: viaDirectCtlAuto.moe_mode_explicit,
                }};
            """,
        },
    ]
    out = run_workbench_js_batch(tmp_path, cases)

    moe_pres = expect_dict(
        out["explicit_moe_preserved_and_cross_phase_reset_all_regimes"]
    )
    assert moe_pres["sameMode"] == "grouped_in_hbm"
    assert moe_pres["sameExp"] is True
    assert moe_pres["crossMode"] == "grouped_in_hbm"
    assert moe_pres["crossExp"] is True
    assert moe_pres["dirAutoMode"] == "grouped_in_hbm"
    assert moe_pres["dirAutoExp"] is True
    assert moe_pres["dirXlaMode"] == "grouped_in_hbm"
    assert moe_pres["dirXlaExp"] is True
    assert moe_pres["presetMode"] == "grouped_in_hbm"
    assert moe_pres["presetExp"] is True

    rst_moe_res = expect_dict(out["empty_regimes_reset_preserves_base_moe_mode"])
    assert rst_moe_res["moe_mode"] == "grouped_in_hbm"
    assert rst_moe_res["moe_mode_explicit"] is True

    moe_rst = expect_dict(out["phase_moe_reset_compiled_xla_and_direct_phase_change"])
    assert moe_rst["xlaPhaseMode"] == "masked_on_chip"
    assert moe_rst["xlaPhaseExp"] is False
    assert moe_rst["xlaDirectMode"] == "masked_on_chip"
    assert moe_rst["xlaDirectExp"] is False
    assert moe_rst["autoDirectMode"] == "masked_on_chip"
    assert moe_rst["autoDirectExp"] is False


def _assert_serialized_ple_sat_vs_dec(
    monkeypatch: pytest.MonkeyPatch, q_chip: advisor.ChipSpec
) -> None:
    """Verify serialized PLE sat-vs-decode layouts and base override extraction."""
    ple_prof, ple_preset = _make_ple_csa_profile(
        monkeypatch, "edge-cov-ple", decode_execution="ced"
    )
    dec_lay = advisor.ParallelLayout(
        tp=TP_8,
        ep=TP_8,
        dp=1,
        execution="ced",
        host_table_hbm_overrides=(("ple_tbl", False),),
    )
    sat_lay = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="full",
        host_table_hbm_overrides=(("ple_tbl", True),),
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType(
            {
                **models.DEPLOYMENT_PRESETS,
                ple_prof.name: dataclasses.replace(
                    ple_preset, decode=dec_lay, saturation=sat_lay
                ),
            }
        ),
    )
    ple_sw = advisor.advise_regimes(ple_prof, q_chip)
    no_un_sw = dataclasses.replace(ple_sw, unoverridden_phase_layouts=())
    for sw_case in (ple_sw, no_un_sw):
        ser_rows = workbench.serialize_workbench_regimes(
            ple_prof,
            sw_case,
            ple_sw.parallelism,
            ple_sw.prefill_parallelism or ple_sw.parallelism,
        )
        assert ser_rows
        sat_wl = next(
            expect_dict(row["workload"])
            for row in ser_rows
            if str(row["label"]).startswith("Decode Saturated")
        )
        dec_wl = next(
            expect_dict(row["workload"])
            for row in ser_rows
            if str(row["label"]).startswith("Decode Med")
        )
        assert sat_wl["layout_execution"] == "full"
        assert sat_wl["layout_host_table_hbm_overrides"] == [["ple_tbl", True]]
        assert dec_wl["layout_execution"] == "ced"
        assert dec_wl["layout_host_table_hbm_overrides"] == [["ple_tbl", False]]
    non_preset_sw = dataclasses.replace(
        no_un_sw,
        saturation_parallelism=dataclasses.replace(
            no_un_sw.saturation_parallelism or ple_sw.parallelism,
            source="manual",
        ),
    )
    manual_rows = workbench.serialize_workbench_regimes(
        ple_prof,
        non_preset_sw,
        ple_sw.parallelism,
        ple_sw.prefill_parallelism or ple_sw.parallelism,
    )
    assert manual_rows
    manual_sat_wl = next(
        expect_dict(row["workload"])
        for row in manual_rows
        if str(row["label"]).startswith("Decode Saturated")
    )
    assert manual_sat_wl["layout_execution"] == "ced"
    assert manual_sat_wl["layout_host_table_hbm_overrides"] == [["ple_tbl", False]]

    ovr_regimes = (
        dataclasses.replace(
            ple_sw.regimes[0],
            workload={
                **ple_sw.regimes[0].workload,
                "host_table_hbm_overrides": [["ple_tbl", True]],
            },
        ),
        *ple_sw.regimes[1:],
    )
    _, base_t = _extract_explicit_base_overrides(
        dataclasses.replace(
            ple_sw, regimes=ovr_regimes, base_host_table_hbm_overrides=None
        ),
        ple_sw.parallelism,
        ple_sw.prefill_parallelism or ple_sw.parallelism,
    )
    assert base_t is not None
    empty_diff_sw = dataclasses.replace(
        ple_sw,
        regimes=(),
        base_host_table_hbm_overrides=None,
        parallelism=dataclasses.replace(
            ple_sw.parallelism, host_table_hbm_overrides=(("ple_tbl", True),)
        ),
    )
    _, empty_t = _extract_explicit_base_overrides(
        empty_diff_sw,
        ple_sw.parallelism,
        ple_sw.prefill_parallelism or ple_sw.parallelism,
    )
    assert empty_t == {"ple_tbl": True}
    un_dec_ovr = dataclasses.replace(
        ple_sw.parallelism,
        source="manual",
        host_table_hbm_overrides=(("ple_tbl", False),),
    )
    pre_sw_seed = workbench.build_workbench_seed(
        ple_prof,
        q_chip,
        dataclasses.replace(
            ple_sw, parallelism=un_dec_ovr, unoverridden_phase_layouts=()
        ),
    )
    assert expect_dict(pre_sw_seed["layout_axes"])[
        "layout_host_table_hbm_overrides"
    ] == {"ple_tbl": False}


def test_workbench_and_serve_edge_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen_bundle: BundleT
) -> None:
    """Cover edge helper branches in `workbench.py` and `serve.py`."""
    _q_prof, q_chip, _q_sw, _, _ = qwen_bundle
    with pytest.raises(errors.MegakernelConfigError, match="Unsupported upload"):
        _upload_disk_name("bad.txt")
    with pytest.raises(errors.MegakernelConfigError, match="--port"):
        serve.create_workbench_server(model=QWEN, chip=CHIP_TPU7X, port=-1)

    xplane_p = tmp_path / "srv_init.xplane.pb"
    xplane_p.write_bytes(_build_xplane_bytes(synthetic_default=True))
    cal_p = tmp_path / "srv_init.json"
    advisor.calibrate_trace(
        xplane_p, cal_p, options=advisor.CalibrateOptions(chip=CHIP_TPU7X, model=QWEN)
    )
    cal_srv = serve.create_workbench_server(
        model=QWEN,
        chip=CHIP_TPU7X,
        port=0,
        options=serve.WorkbenchServerOptions(measurements=cal_p),
    )
    try:
        assert cal_srv.workbench_state.snapshot()[0] is not None
    finally:
        cal_srv.server_close()

    _assert_serialized_ple_sat_vs_dec(monkeypatch, q_chip)

    custom_prof = build_host_table_profile("custom-non-preset-cal", num_layers=CAL_PP_8)
    with running_workbench_server(custom_prof, CHIP_TPU7X) as (host, port):
        prior_doc = {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {
                "kind": "architectural_prior",
                "chip": CHIP_TPU7X,
                "model": custom_prof.name,
            },
        }
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "prior_phase.json",
                    "content_base64": _json_b64(prior_doc),
                    "phase": "decode",
                },
            )[0]
            == HTTP_BAD_REQUEST
        )
        zero_cal_doc = {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {
                "kind": "xplane",
                "file": "z.xplane.pb",
                "chip": CHIP_TPU7X,
                "model": custom_prof.name,
            },
        }
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "zero_cal.json",
                    "content_base64": _json_b64(zero_cal_doc),
                },
            )[0]
            == HTTP_BAD_REQUEST
        )
        assert (
            post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "raw_bad_pp.xplane.pb",
                    "content_base64": _xplane_b64(),
                    "pp": custom_prof.num_layers + 1,
                },
            )[0]
            == HTTP_BAD_REQUEST
        )
        kv_resp = post_json_ok(host, port, "/api/advise", {"kv_split": TP_2})
        assert "recommended_scope" in expect_dict(kv_resp["report"])


def test_serve_rejects_non_mapping_efficiency_payload() -> None:
    """Verify `_apply_base_tuning_defaults` & `/api/advise` reject bad efficiency."""
    prof = advisor.resolve_model_profile(QWEN)
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    eff_wl = dataclasses.replace(
        make_workload(),
        efficiency=advisor.EfficiencySpec(eta_dense=0.42, eta_hbm=0.81),
    )
    eff_state = _WorkbenchServerState(prof, chip, base_workload=eff_wl)
    for bad_eff in ("not_a_mapping", [0.5], 0.5):
        with pytest.raises(errors.MegakernelConfigError, match="efficiency"):
            _apply_base_tuning_defaults(
                make_workload(),
                {"efficiency": bad_eff},
                eff_wl,
            )
        with pytest.raises(errors.MegakernelConfigError, match="efficiency"):
            _dispatch_post_route(
                eff_state,
                "/api/advise",
                {"phase": "decode", "efficiency": bad_eff},
            )


def test_matches_startup_bucket_schedule_sat_tables_and_moe_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_matches_startup_bucket_schedule` sat overrides and MoE fallback."""
    ple_tbl = build_engram_host_table(name="ple_tbl", hbm_resident=True)
    prof = build_host_table_profile("bucket-sat-moe", host_tables=(ple_tbl,))
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    base_preset = models.DEPLOYMENT_PRESETS[QWEN]
    dec_tp8 = advisor.ParallelLayout(
        tp=TP_8, ep=TP_8, dp=1, execution="full", host_table_hbm_overrides=()
    )
    sat_dp8 = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="full",
        host_table_hbm_overrides=(("ple_tbl", False),),
    )
    sat_preset = models.DeploymentPreset(
        decode=dec_tp8, prefill=base_preset.prefill, saturation=sat_dp8
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType({**models.DEPLOYMENT_PRESETS, prof.name: sat_preset}),
    )
    sw_sat = advisor.advise_regimes(
        prof,
        chip,
        options=advisor.RegimeSweepOptions(
            base_workload=specs.WorkloadSpec(
                host_table_hbm_overrides=(("ple_tbl", True),)
            )
        ),
    )
    assert sw_sat.saturation_parallelism is not None
    sat_p = sw_sat.saturation_parallelism
    sat_wl = specs.WorkloadSpec(
        phase="decode",
        batch=constants.SATURATION_BASE_BATCH,
        tp=sat_p.tp,
        ep=sat_p.ep,
        dp=sat_p.dp,
        pp=sat_p.pp,
        dcp=sat_p.dcp,
        pcp=sat_p.pcp,
        host_table_hbm_overrides=(("ple_tbl", True),),
        layout_host_table_hbm_overrides=(("ple_tbl", False),),
    )
    assert _matches_startup_bucket_schedule(sat_wl, sw_sat)
    assert not _matches_startup_bucket_schedule(
        dataclasses.replace(sat_wl, host_table_hbm_overrides=(("ple_tbl", False),)),
        sw_sat,
    )

    alt_regime = dataclasses.replace(
        sw_sat.regimes[0],
        workload={
            **sw_sat.regimes[0].workload,
            "moe_mode": "grouped_on_chip",
            "moe_mode_explicit": True,
        },
    )
    sw_moe = dataclasses.replace(
        sw_sat,
        regimes=(alt_regime, *sw_sat.regimes[1:]),
    )
    ref_dec = serve.sweep_reference_workload(sw_moe, phase="decode")
    assert (ref_dec.moe_mode, ref_dec.moe_mode_explicit) != ("grouped_on_chip", True)
    moe_wl = dataclasses.replace(
        ref_dec,
        moe_mode="grouped_on_chip",
        moe_mode_explicit=True,
    )
    assert _matches_startup_bucket_schedule(moe_wl, sw_moe)


def test_serve_op_overhead_us_nullable_reset_and_read_payload_null(
    tmp_path: Path,
    qwen_bundle: BundleT,
) -> None:
    """Verify server op_overhead_us omit/null reset and JS readPayload null default."""
    profile, chip_spec, _, wb_html, _ = qwen_bundle
    custom_gap_us = 5.0
    base_wl = advisor.WorkloadSpec(op_overhead_us=custom_gap_us)
    state = _WorkbenchServerState(profile, chip_spec, base_workload=base_wl)

    adv_req = {"phase": "decode", "batch": B_DEF, "tp": TP_8, "ep": TP_8, "dcp": 1}
    _, inherited_resp = _dispatch_post_route(state, "/api/advise", adv_req)
    inherited_rep = expect_dict(inherited_resp["report"])
    inherited_gap = expect_dict(expect_dict(inherited_rep["metrics"])["launch_gap_us"])
    assert float(cast("float", inherited_gap["value"])) == pytest.approx(custom_gap_us)

    _, reset_resp = _dispatch_post_route(
        state, "/api/advise", {**adv_req, "op_overhead_us": None}
    )
    reset_rep = expect_dict(reset_resp["report"])
    reset_gap = expect_dict(expect_dict(reset_rep["metrics"])["launch_gap_us"])
    assert float(cast("float", reset_gap["value"])) == pytest.approx(
        advisor.constants.DEFAULT_LAUNCH_GAP_VAL_US
    )
    assert reset_gap["value"] != custom_gap_us

    require_js_runtime()
    seed = dict(extract_workbench_seed(wb_html))
    regimes_list = [expect_dict(r) for r in expect_list(seed["regimes"])]
    reg0, reg1, reg2 = (
        dict(regimes_list[0]),
        dict(regimes_list[1]),
        dict(regimes_list[2]),
    )
    reg0_wl = dict(expect_dict(reg0["workload"]))
    reg0_wl.pop("op_overhead_us", None)
    reg0["workload"] = reg0_wl
    reg1_wl = dict(expect_dict(reg1["workload"]))
    explicit_gap_us = 3.5
    reg1_wl["op_overhead_us"] = explicit_gap_us
    reg1["workload"] = reg1_wl
    reg2_wl = dict(expect_dict(reg2["workload"]))
    reg2_wl["op_overhead_us"] = 0.0
    reg2["workload"] = reg2_wl
    regimes_list[0], regimes_list[1], regimes_list[2] = reg0, reg1, reg2
    seed["regimes"] = regimes_list
    out = run_workbench_js_batch(
        tmp_path,
        [
            {
                "name": "op_overhead_us_read_payload",
                "seed": seed,
                "domMeta": extract_html_dom_metadata(wb_html),
                "routes": {"/api/advise": seed["default_eval"]},
                "code": """
                    window.wbPinRegime(0, 'A');
                    window.wbSetDispatchRegime('auto');
                    window.wbPinRegime(1, 'A');
                    window.wbSetDispatchRegime('auto');
                    window.wbPinRegime(2, 'A');
                    window.wbSetDispatchRegime('auto');
                    return state.requests
                      .filter((r) => r.route === '/api/advise')
                      .map((r) => r.body.op_overhead_us);
                """,
            }
        ],
    )
    posted_gaps = expect_list(out["op_overhead_us_read_payload"])
    assert len(posted_gaps) == CONFIDENCE_COUNT_3
    assert posted_gaps[0] is None
    assert posted_gaps[1] == pytest.approx(explicit_gap_us)
    assert posted_gaps[2] == 0.0


def test_serve_advise_and_phase_map_preserve_pinned_saturation_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/api/advise` and `/api/phase_map` keep pinned saturation layout."""
    prof, base_preset = _make_ple_csa_profile(
        monkeypatch, "serve-sat-inherit-prof", decode_execution="ced"
    )
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    dec_lay = advisor.ParallelLayout(
        tp=TP_8,
        ep=TP_8,
        dp=1,
        execution="ced",
        host_table_hbm_overrides=(("ple_tbl", False), ("extra_tbl", False)),
    )
    sat_lay = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="full",
        host_table_hbm_overrides=(("ple_tbl", True), ("extra_tbl", False)),
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType(
            {
                **models.DEPLOYMENT_PRESETS,
                prof.name: dataclasses.replace(
                    base_preset, decode=dec_lay, saturation=sat_lay
                ),
            }
        ),
    )
    state = _WorkbenchServerState(prof, chip)
    _, sweep = state.snapshot()
    sat_entry = next(e for e in sweep.regimes if e.label.startswith("Decode Saturated"))
    sat_req = {
        k: v
        for k, v in sat_entry.workload.items()
        if k
        not in (
            "efficiency",
            "execution",
            "host_table_hbm_overrides",
            "layout_execution",
            "layout_host_table_hbm_overrides",
        )
    }
    sat_req["execution"] = None

    adv_status, adv_resp = _dispatch_post_route(state, "/api/advise", sat_req)
    assert int(adv_status) == HTTP_STATUS_OK
    adv_rep = expect_dict(adv_resp["report"])
    assert adv_rep["execution"] == "full"
    assert adv_rep["host_table_hbm_overrides"] == (
        ("extra_tbl", False),
        ("ple_tbl", True),
    )

    pm_status, pm_resp = _dispatch_post_route(state, "/api/phase_map", sat_req)
    assert int(pm_status) == HTTP_STATUS_OK
    assert pm_resp["bucket_schedule"] == regimes.build_bucket_schedule(sweep).to_dict()
    assert "bucket_schedule_note" not in pm_resp


def test_phase_map_cell_err_active_tokens_and_global_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed phase-map cells report per-core tokens and reject global errors."""
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    ced_prof, _ = _make_ple_csa_profile(
        monkeypatch, "pm-per-core-err-prof", tables=(), decode_execution="full"
    )
    ced_prof = dataclasses.replace(
        ced_prof,
        sparse_attn=make_sparse_spec(
            kind="csa",
            window_tokens=CTX_8K,
            window_bytes_per_token=1024.0,
            select_tokens=MIN_GRID_512,
        ),
    )
    ced_sw = advisor.advise_regimes(
        ced_prof,
        chip,
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    ced_mixed_base = dataclasses.replace(
        regimes.sweep_reference_workload(ced_sw, phase="mixed"),
        execution="ced",
        spec_tokens=0,
    )
    mixed_pm = regimes.build_phase_map_payload(
        ced_prof,
        chip,
        ced_sw,
        options=regimes.PhaseMapOptions(phase="mixed", base_workload=ced_mixed_base),
    )
    mixed_cells = [expect_dict(c) for c in expect_list(mixed_pm["cells"])]
    cell_64_bad = next(
        c
        for c in mixed_cells
        if c["tokens"] == B_64 and int(cast("int", c["context"])) <= CTX_8K
    )
    assert cell_64_bad["valid"] is False
    assert cell_64_bad["active_tokens"] == B_64
    assert any(c["valid"] is True for c in mixed_cells)

    # Reject globally invalid `phase_ref` (`execution="ced"` + `pcp > 1`) up front.
    bad_pcp_wl = dataclasses.replace(
        regimes.sweep_reference_workload(ced_sw, phase="prefill"),
        tp=TP_4,
        dp=TP_2,
        ep=TP_8,
        pcp=PCP_2,
        execution="ced",
    )
    with pytest.raises(errors.MegakernelConfigError, match="pcp > 1"):
        regimes.build_phase_map_payload(
            ced_prof,
            chip,
            ced_sw,
            options=regimes.PhaseMapOptions(phase="prefill", base_workload=bad_pcp_wl),
        )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType(
            {k: v for k, v in models.DEPLOYMENT_PRESETS.items() if k != ced_prof.name}
        ),
    )
    srv_state = _WorkbenchServerState(ced_prof, chip)
    with pytest.raises(errors.MegakernelConfigError, match="pcp > 1"):
        _dispatch_post_route(
            srv_state,
            "/api/phase_map",
            {
                "phase": "prefill",
                "tp": TP_4,
                "dp": TP_2,
                "ep": TP_8,
                "pcp": PCP_2,
                "execution": "ced",
            },
        )

    # Prefill and mixed with pcp=2 error cells report per-core active_tokens.
    orig_advise = regimes.advise

    def _fail_512(
        profile: models.ModelProfile,
        wl: specs.WorkloadSpec,
        chip_spec: advisor.ChipSpec,
        *,
        measurements: specs.MeasurementsData | None = None,
        priors: specs.CostModelPriors = specs.DEFAULT_COST_MODEL_PRIORS,
    ) -> specs.AdvisorReport:
        """Raise a synthetic cell-specific config error at 512 per-core tokens."""
        target_chunk = MIN_GRID_512 * PCP_2 if wl.phase == "prefill" else MIN_GRID_512
        if wl.chunk_size == target_chunk:
            msg = "synthetic 512-token cell config failure"
            raise errors.MegakernelConfigError(msg)
        return orig_advise(
            profile, wl, chip_spec, measurements=measurements, priors=priors
        )

    monkeypatch.setattr(regimes, "advise", _fail_512)
    pcp_pre_wl = dataclasses.replace(
        regimes.sweep_reference_workload(ced_sw, phase="prefill"),
        tp=TP_4,
        dp=TP_2,
        ep=TP_8,
        pcp=PCP_2,
        execution="full",
    )
    pcp_pm = regimes.build_phase_map_payload(
        ced_prof,
        chip,
        ced_sw,
        options=regimes.PhaseMapOptions(phase="prefill", base_workload=pcp_pre_wl),
    )
    pcp_cell_512 = next(
        expect_dict(c)
        for c in expect_list(pcp_pm["cells"])
        if expect_dict(c)["tokens"] == MIN_GRID_512
    )
    assert pcp_cell_512["valid"] is False
    assert pcp_cell_512["active_tokens"] == MIN_GRID_512

    pcp_mix_wl = dataclasses.replace(
        regimes.sweep_reference_workload(ced_sw, phase="mixed"),
        tp=TP_4,
        dp=TP_2,
        ep=TP_8,
        pcp=PCP_2,
        spec_tokens=0,
        execution="full",
    )
    pcp_mix_pm = regimes.build_phase_map_payload(
        ced_prof,
        chip,
        ced_sw,
        options=regimes.PhaseMapOptions(phase="mixed", base_workload=pcp_mix_wl),
    )
    pcp_mix_cells = [expect_dict(c) for c in expect_list(pcp_mix_pm["cells"])]
    pcp_mix_512 = next(c for c in pcp_mix_cells if c["tokens"] == MIN_GRID_512)
    assert pcp_mix_512["valid"] is False
    dec_tok = int(cast("int", pcp_mix_512["batch"])) // TP_2
    chunk_tok = int(cast("int", pcp_mix_512["chunk_size"]))
    assert pcp_mix_512["active_tokens"] == dec_tok + math.ceil(chunk_tok / PCP_2)
    assert pcp_mix_512["active_tokens"] == MIN_GRID_512
    assert any(c["valid"] is True for c in pcp_mix_cells)


def test_wb_on_phase_change_decode_to_verify_preserves_saturation_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JS decode->verify from pinned saturation keeps saturation layout."""
    require_js_runtime()
    prof, base_preset = _make_ple_csa_profile(
        monkeypatch, "js-sat-verify-prof", decode_execution="ced"
    )
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    dec_lay = advisor.ParallelLayout(
        tp=TP_8,
        ep=TP_8,
        dp=1,
        execution="ced",
        host_table_hbm_overrides=(("ple_tbl", False), ("extra_tbl", False)),
    )
    sat_lay = advisor.ParallelLayout(
        tp=1,
        ep=TP_8,
        dp=TP_8,
        execution="full",
        host_table_hbm_overrides=(("ple_tbl", True), ("extra_tbl", False)),
    )
    monkeypatch.setattr(
        models,
        "DEPLOYMENT_PRESETS",
        MappingProxyType(
            {
                **models.DEPLOYMENT_PRESETS,
                prof.name: dataclasses.replace(
                    base_preset, decode=dec_lay, saturation=sat_lay
                ),
            }
        ),
    )
    sw = advisor.advise_regimes(prof, chip)
    html_doc = workbench.render_workbench_html(prof, chip, sw, mode="live")
    seed = extract_workbench_seed(html_doc)
    sat_idx = next(
        i for i, e in enumerate(sw.regimes) if e.label.startswith("Decode Saturated")
    )
    out = run_workbench_js_batch(
        tmp_path,
        [
            {
                "name": "sat_decode_to_verify",
                "seed": seed,
                "domMeta": extract_html_dom_metadata(html_doc),
                "routes": {"/api/advise": seed["default_eval"]},
                "code": f"""
                    window.wbPinRegime({sat_idx}, 'A');
                    byId('ctl-phase').value = 'verify';
                    window.wbOnPhaseChange();
                    const adv = state.requests
                      .filter((r) => r.route === '/api/advise')
                      .slice(-1)[0].body;
                    const pleLbls = document.querySelectorAll('[data-host-table-lbl]');
                    return {{
                      execCtl: byId('ctl-execution').value,
                      execLbl: byId('lbl-execution').textContent,
                      pleCtl: byId('ctl-host-table-ple_tbl').value,
                      pleLbl: pleLbls[0].textContent,
                      advExec: adv.execution,
                      advTables: adv.host_table_hbm_overrides,
                      advTp: adv.tp,
                      advDp: adv.dp,
                    }};
                """,
            }
        ],
    )
    res = expect_dict(out["sat_decode_to_verify"])
    assert res["execCtl"] == "full"
    assert res["execLbl"] == "full"
    assert res["pleCtl"] == "true"
    assert res["advExec"] is None
    assert res["advTables"] is None
    assert (res["advTp"], res["advDp"]) == (TP_1, TP_8)


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_serve_api_advise_matches_python_api(model_slug: str) -> None:
    """Verify `POST /api/advise` matches `advisor.advise()` for a preset."""
    profile = advisor.resolve_model_profile(model_slug)
    chip_spec = advisor.resolve_chip_spec(CHIP_TPU7X)
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=B_DEF,
        context=CTX_8K,
        tp=decode_layout.tp,
        ep=decode_layout.ep,
        dp=decode_layout.dp,
        pp=decode_layout.pp,
        dcp=decode_layout.dcp,
        pcp=decode_layout.pcp,
        layout_execution=decode_layout.execution,
        layout_host_table_hbm_overrides=decode_layout.host_table_hbm_overrides,
    )
    expected_rep_raw = advisor.advise(profile, workload, chip_spec)
    expected_report = json.loads(json.dumps(expected_rep_raw.to_dict()))
    expected_waterfall = json.loads(
        json.dumps(dataclasses.asdict(verdict.compute_waterfall_bars(expected_rep_raw)))
    )
    with running_workbench_server(model_slug, CHIP_TPU7X) as (host, port):
        get_status, html_text = get_text(host, port, "/")
        assert get_status == HTTP_STATUS_OK
        seed = extract_workbench_seed(html_text)
        assert seed["mode"] == "live"
        assert seed["model"] == model_slug
        default_eval = expect_dict(seed["default_eval"])
        assert "zero_floor_report" not in default_eval
        assert set(default_eval) == {"report", "waterfall"}

        response_body = post_json_ok(
            host,
            port,
            "/api/advise",
            {
                "phase": "decode",
                "batch": B_DEF,
                "context": CTX_8K,
                "tp": decode_layout.tp,
                "ep": decode_layout.ep,
                "dp": decode_layout.dp,
                "pp": decode_layout.pp,
                "dcp": decode_layout.dcp,
                "pcp": decode_layout.pcp,
            },
        )
        assert set(response_body) == {"report", "waterfall"}
        assert response_body["report"] == expected_report
        assert response_body["waterfall"] == expected_waterfall


def test_serve_phase_map_preserves_bucket_schedule_for_startup_regimes(
    live_qwen_server: tuple[str, int],
    qwen_bundle: BundleT,
) -> None:
    """Verify unmodified startup regime workloads retain `bucket_schedule`."""
    _, _, sweep, _, _ = qwen_bundle
    expected_schedule = regimes.build_bucket_schedule(sweep).to_dict()
    decode_med = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Med")
    )
    host, port = live_qwen_server

    med_payload = post_json_ok(host, port, "/api/phase_map", dict(decode_med.workload))
    assert med_payload["bucket_schedule"] == expected_schedule
    assert "bucket_schedule_note" not in med_payload

    for entry in sweep.regimes:
        reg_payload = post_json_ok(host, port, "/api/phase_map", dict(entry.workload))
        assert reg_payload["bucket_schedule"] == expected_schedule, entry.label
        assert "bucket_schedule_note" not in reg_payload, entry.label

    decode_med_flat = {
        key: val for key, val in decode_med.workload.items() if key != "efficiency"
    }
    for override in (
        {"eta_dense": 0.5},
        {"moe_mode": "masked_on_chip", "moe_mode_explicit": True},
        {"kv_split": TP_4},
        {"hbm_utilization_cap": 0.7},
        {"dispatch_regime": "zero_floor"},
        {"ring_plan": {"dense_slots": 3, "expert_slots": 2}},
    ):
        ov_payload = post_json_ok(
            host,
            port,
            "/api/phase_map",
            {**decode_med_flat, **override},
        )
        assert "bucket_schedule" not in ov_payload
        assert "bucket_schedule_note" in ov_payload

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
"""HTTP API, static export, and CLI guard tests for the Python-backed workbench."""

from __future__ import annotations

import asyncio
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
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast
from xml.parsers import expat

import pytest

from tests.megakernel.advisor_test_helpers import (
    build_engram_host_table,
    build_host_table_profile,
    build_override_sweep_pair,
    build_tp_flip_profiles,
    expect_dict,
    expect_list,
    extract_html_dom_metadata,
    extract_workbench_seed,
    make_hf_config,
    make_sparse_spec,
    make_workload,
    post_json,
    post_json_ok,
    register_synthetic_config,
    require_js_runtime,
    run_workbench_js_batch,
    running_workbench_server,
    send_raw_http_bytes,
)
from tests.megakernel.test_advisor_calibrate import (
    _build_perfetto_trace,
    _build_xplane_bytes,
    _XlaModuleSpec,
)
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    assets,
    cli,
    constants,
    models,
    regimes,
    serve,
    specs,
    verdict,
    workbench,
)
from vllm_torchtpu.megakernel.advisor.regimes import _evaluate_sweep_workloads
from vllm_torchtpu.megakernel.advisor.report import _render_flags_pills
from vllm_torchtpu.megakernel.advisor.serve import (
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_PORT,
    MAX_TCP_PORT,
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
    _WorkbenchHTTPServer,
    _WorkbenchServerState,
    validate_loopback_host,
)
from vllm_torchtpu.megakernel.advisor.verdict import ROUND_US_DECIMALS
from vllm_torchtpu.megakernel.advisor.workbench import (
    CONFIDENCE_PROV_TAG,
    _extract_explicit_base_overrides,
    _initial_shell_fields,
    _initial_warn_banner_text,
    _visible_report_flags,
)
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core.exec_spec import Tiles

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

SVG_BLOCK_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
ADVISOR_DATA_RE = re.compile(
    r'<script\s+id="advisor-data"\s+type="application/json">(.*?)</script>',
    re.DOTALL,
)
BANNED_JS_PHYSICS_SYMBOLS: tuple[str, ...] = (
    "evaluateWorkload",
    "computePerTokenVmem",
    "expertsHitBusiest",
    "allReduceCost",
    "dsaStageSeconds",
    "traceEventsToMeas",
    "buildLiveBucketSchedule",
)
HTTP_STATUS_OK = 200
HTTP_STATUS_BAD_REQUEST = 400
HTTP_STATUS_PAYLOAD_TOO_LARGE = 413
ARGPARSE_USAGE_EXIT_CODE = 2
TEST_IPV6_PORT = 8765
INVALID_BATCH_FLOAT = 16.9
DP_PREFILL_SIZE = 2
TP_PREFILL_SIZE = 4
EP_PREFILL_SIZE = 8
QWEN_SMALL_BATCH = 4
QWEN_HIGH_TOKENS = 64
QWEN_CONTEXT_4K = 4096
QWEN_LONG_PREFILL_ISL = 16384
QWEN_PREFILL_PP_8 = 8
QWEN_TP_EP_8 = 8
HOST_HEAD_PER_OP_US = 120.0
HOST_HEAD_FUSED_US = 20.0
HOST_HEAD_DELTA_EXPECTED_US = -(HOST_HEAD_PER_OP_US - HOST_HEAD_FUSED_US)
CALIBRATED_HOST_HEAD_PER_OP_US = 45.0
WATERFALL_RESIDUAL_TOL_US = 0.5 * (10.0 ** (-ROUND_US_DECIMALS))
HTTP_STATUS_FORBIDDEN = 403
HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE = 415
MIN_MIXED_GRID_TOKENS = 2
MAX_MIXED_ACTIVE_TOKENS = 4096
CAL_PP_STAGE_COUNT = 8
WIDE_EP_AXIS = 256
CUSTOM_CONTEXT_LEN = 128
CUSTOM_RING_SLOTS = 2
CUSTOM_DMA_SLOTS = 3
LIVE_PP_STAGE_COUNT = 2
GJS_TIMEOUT_S = 30.0
CAL_CUSTOM_BATCH = 64
PREFILL_MB_LOW = 2
PREFILL_MB_HIGH = 4
DEFAULT_RESET_BATCH = 16
SOURCE_DIM_BATCH_16 = 16
SOURCE_DIM_BATCH_32 = 32
SOURCE_DIM_TP_8 = 8
SOURCE_DIM_EP_8 = 8
SOURCE_DIM_TP_1 = 1
SOURCE_DIM_DCP_4 = 4
SOURCE_DIM_PCP_2 = 2
SOURCE_DIM_EP_4 = 4
SOURCE_DIM_BAD_TP_3 = 3
BROWSER_PROBE_TIMEOUT_S = 1.5
TEST_POLL_INTERVAL_S = 0.05
CONFIDENCE_REGIME_COUNT = 3
AXIS_PARITY_GRID_CELLS = 288


async def _exec_script(exe: str, script_path: Path) -> tuple[int, str, str]:
    """Execute `exe script_path` asynchronously with bounded timeout."""
    proc = await asyncio.create_subprocess_exec(
        exe,
        str(script_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await asyncio.wait_for(
        proc.communicate(), timeout=GJS_TIMEOUT_S
    )
    return (
        int(proc.returncode or 0),
        stdout_bytes.decode("utf-8"),
        stderr_bytes.decode("utf-8"),
    )


_JS_RUNTIME_CANDIDATES: tuple[str, ...] = ("node", "nodejs", "gjs")
_JS_PRINT_SHIM = (
    'if (typeof globalThis.print !== "function") { '
    "globalThis.print = (...args) => console.log(...args); "
    "}\n"
)


def _find_js_runtime() -> str | None:
    """Return the first installed headless JS runtime (`node`, `nodejs`, or `gjs`)."""
    for candidate in _JS_RUNTIME_CANDIDATES:
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    return None


def _require_js_runtime() -> str:
    """Return an available JS runtime binary or skip when none is installed locally."""
    js_bin = _find_js_runtime()
    if js_bin is None:
        pytest.skip("no JS runtime (node/nodejs/gjs) installed")
    assert js_bin is not None
    return js_bin


def _wrap_js_driver_for_runtime(driver_js: Path) -> Path:
    """Prepend a `globalThis.print` shim so drivers run identically on Node and GJS."""
    wrapped = driver_js.with_name(f"{driver_js.stem}.run{driver_js.suffix}")
    wrapped.write_text(
        _JS_PRINT_SHIM + driver_js.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return wrapped


def _run_workbench_js(js_bin: str, driver_js: Path) -> str:
    """Run a workbench JS driver under `node`/`nodejs`/`gjs` and return stdout."""
    wrapped_js = _wrap_js_driver_for_runtime(driver_js)
    rc, stdout_text, stderr_text = asyncio.run(_exec_script(js_bin, wrapped_js))
    if rc != 0:
        msg = f"{Path(js_bin).name} exited {rc}: {stderr_text or stdout_text}"
        raise AssertionError(msg)
    return stdout_text


def _expect_dict(value: object) -> dict[str, object]:
    """Require an exact `dict` instance and return it narrowed for typing."""
    assert type(value) is dict
    return cast("dict[str, object]", value)


def _expect_list(value: object) -> list[object]:
    """Require an exact `list` instance and return it narrowed for typing."""
    assert type(value) is list
    return cast("list[object]", value)


@contextmanager
def _running_workbench_server(
    model_slug: str = "qwen3.5-397b",
    chip_name: str = "tpu7x",
) -> Generator[tuple[str, int]]:
    """Start an ephemeral loopback workbench server and yield `(host, port)`."""
    server = advisor.create_workbench_server(
        model=model_slug,
        chip=chip_name,
        host="127.0.0.1",
        port=0,
    )
    host = str(server.server_address[0])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _get_text(host: str, port: int, path: str) -> tuple[int, str]:
    """Send an HTTP GET request over loopback and return `(status, body_text)`."""
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, object],
) -> tuple[int, dict[str, object]]:
    """Send a JSON HTTP POST request and return `(status_code, decoded_json)`."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=30.0)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


@pytest.mark.parametrize("model_slug", sorted(advisor.MODEL_PRESETS))
def test_serve_api_advise_matches_python_api(model_slug: str) -> None:
    """Verify `POST /api/advise` matches `advisor.advise()` for a preset."""
    profile = advisor.resolve_model_profile(model_slug)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=8192,
        tp=decode_layout.tp,
        ep=decode_layout.ep,
        dp=decode_layout.dp,
        pp=decode_layout.pp,
        dcp=decode_layout.dcp,
        pcp=decode_layout.pcp,
        layout_execution=decode_layout.execution,
        layout_host_table_hbm_overrides=decode_layout.host_table_hbm_overrides,
    )
    report = advisor.advise(profile, workload, chip_spec)
    expected_report = json.loads(json.dumps(report.to_dict()))
    expected_waterfall = json.loads(
        json.dumps(dataclasses.asdict(advisor.workbench.compute_waterfall_bars(report)))
    )
    with _running_workbench_server(model_slug=model_slug) as (host, port):
        get_status, html_text = _get_text(host, port, "/")
        assert get_status == HTTP_STATUS_OK
        match = ADVISOR_DATA_RE.search(html_text)
        assert match is not None
        seed = json.loads(match.group(1).replace("<\\/", "</"))
        assert seed["mode"] == "live"
        assert seed["model"] == model_slug
        default_eval = _expect_dict(seed["default_eval"])
        assert "zero_floor_report" not in default_eval
        assert set(default_eval) == {"report", "waterfall"}

        status, response_body = _post_json(
            host,
            port,
            "/api/advise",
            {
                "phase": "decode",
                "batch": 16,
                "context": 8192,
                "tp": decode_layout.tp,
                "ep": decode_layout.ep,
                "dp": decode_layout.dp,
                "pp": decode_layout.pp,
                "dcp": decode_layout.dcp,
                "pcp": decode_layout.pcp,
            },
        )
        assert status == HTTP_STATUS_OK
        assert set(response_body) == {"report", "waterfall"}
        assert response_body["report"] == expected_report
        assert response_body["waterfall"] == expected_waterfall


def test_serve_api_phase_map_matches_bucket_schedule() -> None:
    """Verify `POST /api/phase_map` verdicts and bucket schedule match Python."""
    model_slug = "qwen3.5-397b"
    profile = advisor.resolve_model_profile(model_slug)
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_layout = advisor.DEPLOYMENT_PRESETS[model_slug].decode
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    expected_schedule = advisor.build_bucket_schedule(sweep).to_dict()

    with _running_workbench_server(model_slug=model_slug) as (host, port):
        status, payload = _post_json(
            host,
            port,
            "/api/phase_map",
            {
                "phase": "decode",
                "tp": decode_layout.tp,
                "ep": decode_layout.ep,
                "dp": decode_layout.dp,
                "pp": decode_layout.pp,
                "dcp": decode_layout.dcp,
                "pcp": decode_layout.pcp,
            },
        )
        assert status == HTTP_STATUS_OK
        assert payload["token_grid"] == list(advisor.workbench.PHASE_TOKEN_GRID)
        assert payload["context_grid"] == list(advisor.workbench.PHASE_CONTEXT_GRID)
        assert payload["bucket_schedule"] == expected_schedule
        cells = _expect_list(payload["cells"])
        assert cells
        sample_cell = _expect_dict(cells[0])
        tokens_val = sample_cell["tokens"]
        context_val = sample_cell["context"]
        assert type(tokens_val) is int
        assert type(context_val) is int
        direct = advisor.advise(
            profile,
            advisor.WorkloadSpec(
                phase="decode",
                batch=tokens_val * decode_layout.dp,
                context=context_val,
                tp=decode_layout.tp,
                ep=decode_layout.ep,
                dp=decode_layout.dp,
                pp=decode_layout.pp,
                dcp=decode_layout.dcp,
                pcp=decode_layout.pcp,
            ),
            chip_spec,
        )
        assert sample_cell["recommended_scope"] == direct.recommended_scope
        assert sample_cell["core_ready_scope"] == direct.core_ready_scope
        assert sample_cell["core_support"] == direct.core_support


@pytest.mark.parametrize(
    ("filename", "trace_kind"),
    [
        pytest.param("sample.json", "perfetto_json", id="perfetto-json"),
        pytest.param("sample.json.gz", "perfetto_gz", id="perfetto-json-gz"),
        pytest.param("sample.xplane.pb", "xplane", id="xplane-pb"),
    ],
)
def test_serve_api_calibrate_parses_trace_formats(
    filename: str,
    trace_kind: str,
    tmp_path: Path,
) -> None:
    """Verify `POST /api/calibrate` parses trace formats and activates priors."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    if trace_kind == "xplane":
        raw_bytes = _build_xplane_bytes(synthetic_default=True)
        src_path = tmp_path / "sample.xplane.pb"
    else:
        raw_bytes = (
            gzip.compress(perfetto_bytes)
            if trace_kind == "perfetto_gz"
            else perfetto_bytes
        )
        src_path = tmp_path / "sample.json"
    src_path.write_bytes(perfetto_bytes if trace_kind != "xplane" else raw_bytes)
    expected = advisor.calibrate_trace(
        src_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": filename,
                "content_base64": base64.b64encode(raw_bytes).decode("ascii"),
            },
        )
        assert status == HTTP_STATUS_OK
        raw_meas = _expect_dict(body["measurements"])
        assert "launch_gap_us" in raw_meas
        assert {key: val for key, val in raw_meas.items() if key != "source"} == {
            key: val for key, val in expected.items() if key != "source"
        }

        advise_status, advise_body = _post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode", "batch": 16, "context": 8192},
        )
        assert advise_status == HTTP_STATUS_OK
        advise_report = _expect_dict(advise_body["report"])
        advise_metrics = _expect_dict(advise_report["metrics"])
        launch_metric = _expect_dict(advise_metrics["launch_gap_us"])
        assert launch_metric["tag"] == "MEASURED"


def test_serve_api_calibrate_rejects_bad_payloads_and_cleans_tempdirs() -> None:
    """Verify `POST /api/calibrate` rejects corrupt/traversal/oversized payloads."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    temp_root = Path(tempfile.gettempdir())
    before_upload_dirs = {entry.name for entry in temp_root.glob("mka_wb_upload_*")}

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        bad_status, bad_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "corrupt.json",
                "content_base64": base64.b64encode(b"{not valid json").decode("ascii"),
            },
        )
        assert bad_status == HTTP_STATUS_BAD_REQUEST
        assert "Invalid JSON upload" in str(bad_body["error"])

        trav_status, trav_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "../evil.json",
                "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
            },
        )
        assert trav_status == HTTP_STATUS_BAD_REQUEST
        assert "Invalid upload filename" in str(trav_body["error"])

        oversized_len = advisor.serve.MAX_TRACE_UPLOAD_JSON_BODY_BYTES + 1024
        conn = http.client.HTTPConnection(host, port, timeout=15.0)
        try:
            conn.putrequest("POST", "/api/calibrate")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(oversized_len))
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == HTTP_STATUS_PAYLOAD_TOO_LARGE
        finally:
            conn.close()

    after_upload_dirs = {entry.name for entry in temp_root.glob("mka_wb_upload_*")}
    assert after_upload_dirs - before_upload_dirs == set()


def test_workbench_static_html_embeds_snapshot_without_physics_js(
    tmp_path: Path,
) -> None:
    """Verify `--workbench-html` and `serve --export-html` embed zero JS math."""
    wb_html_path = tmp_path / "workbench_cli.html"
    serve_export_path = tmp_path / "workbench_serve.html"
    zero_js_html_path = tmp_path / "audit_zero_js.html"

    wb_exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--regime-sweep",
            "--workbench-html",
            str(wb_html_path),
            "--html",
            str(zero_js_html_path),
        ]
    )
    assert wb_exit_code == 0
    serve_exit_code = advisor.main(
        [
            "serve",
            "--model",
            "qwen3.5-397b",
            "--chip",
            "tpu7x",
            "--export-html",
            str(serve_export_path),
        ]
    )
    assert serve_exit_code == 0

    audit_html = zero_js_html_path.read_text(encoding="utf-8")
    assert "<script" not in audit_html.lower()

    css_source = advisor.assets.load_workbench_css()
    assert ":root[data-theme-light]" in css_source

    js_source = advisor.assets.load_workbench_js()
    for banned_symbol in BANNED_JS_PHYSICS_SYMBOLS:
        assert banned_symbol not in js_source

    for out_path in (wb_html_path, serve_export_path):
        wb_html = out_path.read_text(encoding="utf-8")
        assert wb_html.startswith("<!DOCTYPE html>")
        assert ":root[data-theme-light]" in wb_html
        assert 'id="view-workbench"' in wb_html
        assert 'id="wb-vmem-arena-svg"' in wb_html
        match = ADVISOR_DATA_RE.search(wb_html)
        assert match is not None
        seed = json.loads(match.group(1).replace("<\\/", "</"))
        assert seed["mode"] == "static"
        assert seed["model"] == "qwen3.5-397b"
        default_eval = _expect_dict(seed["default_eval"])
        assert "zero_floor_report" not in default_eval
        assert set(default_eval) == {"report", "waterfall"}
        first_regime = _expect_dict(_expect_list(seed["regimes"])[0])
        first_workload = advisor.specs.workload_spec_from_mapping(
            _expect_dict(first_regime["workload"])
        )
        expected_seed_bars = advisor.workbench.compute_waterfall_bars(
            advisor.advise("qwen3.5-397b", first_workload, "tpu7x")
        )
        assert default_eval["waterfall"] == json.loads(
            json.dumps(dataclasses.asdict(expected_seed_bars))
        )
        for raw_eval in _expect_list(seed["regime_evals"]):
            assert set(_expect_dict(raw_eval)) == {"report", "waterfall"}
        assert "bucket_schedule" not in seed["phase_map"]
        assert seed["bucket_schedule"]["schema"] == advisor.BUCKET_SCHEDULE_SCHEMA
        is_final = True
        for svg_markup in SVG_BLOCK_RE.findall(wb_html):
            parser = expat.ParserCreate()
            parser.Parse(svg_markup, is_final)


@pytest.mark.parametrize(
    ("argv_template", "error_pattern"),
    [
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", f"{0}.0.0.0"],
            r"--host must be loopback",
            id="serve-host-wildcard",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", "203.0.113.10"],
            r"--host must be loopback",
            id="serve-host-public-ip",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--host", ""],
            r"--host must be loopback",
            id="serve-host-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--port", "-1"],
            rf"--port must be in \[0, {MAX_TCP_PORT}\]",
            id="serve-port-negative",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--port", "70000"],
            rf"--port must be in \[0, {MAX_TCP_PORT}\]",
            id="serve-port-above-max",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--chip", ""],
            r"--chip must not be empty",
            id="serve-chip-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", ""],
            r"--export-html requires a non-empty file path",
            id="serve-export-html-empty",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", "{cwd_dir}"],
            r"--export-html path is a directory",
            id="serve-export-html-dir",
        ),
        pytest.param(
            ["serve", "--model", "qwen3.5-397b", "--export-html", "-"],
            r"--export-html requires a non-empty file path, not '-' \(stdout\)",
            id="serve-export-html-stdout",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", ""],
            r"--workbench-html requires a non-empty file path",
            id="workbench-html-empty",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", "{cwd_dir}"],
            r"--workbench-html path is a directory",
            id="workbench-html-dir",
        ),
        pytest.param(
            ["--model", "qwen3.5-397b", "--workbench-html", "-"],
            r"--workbench-html requires a non-empty file path, not '-' \(stdout\)",
            id="workbench-html-stdout",
        ),
    ],
)
def test_serve_cli_enforces_loopback_bind_and_validates_flags(
    argv_template: list[str],
    error_pattern: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `advisor serve` and `--workbench-html` reject bad host/port/paths."""
    cwd_dir = tmp_path / "cwd_serve_clean"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    argv = [str(cwd_dir) if arg == "{cwd_dir}" else arg for arg in argv_template]
    with pytest.raises(errors.MegakernelConfigError, match=error_pattern):
        advisor.main(argv)
    assert list(cwd_dir.iterdir()) == []


def test_serve_cli_supports_config_flag_and_rejects_mutual_exclusion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `advisor serve --config` works, calibrates, and enforces exclusivity."""
    snapshot_path = (
        Path(__file__).resolve().parent
        / "data"
        / "advisor"
        / "hf_configs"
        / "qwen3.5-397b.json"
    )
    cfg_dir = tmp_path / "custom_qwen_dir"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    hf_cfg_path = cfg_dir / "config.json"
    hf_cfg_path.write_text(
        json.dumps(json.loads(snapshot_path.read_text(encoding="utf-8"))["config"]),
        encoding="utf-8",
    )
    export_path = tmp_path / "config_workbench.html"
    exit_code = advisor.main(
        [
            "serve",
            "--config",
            str(hf_cfg_path),
            "--export-html",
            str(export_path),
        ]
    )
    assert exit_code == 0
    html_text = export_path.read_text(encoding="utf-8")
    match = ADVISOR_DATA_RE.search(html_text)
    assert match is not None
    seed = json.loads(match.group(1))
    assert seed["mode"] == "static"

    profile = dataclasses.replace(
        advisor.resolve_model_profile(hf_cfg_path), name="custom_qwen_dir"
    )
    assert profile.name not in advisor.MODEL_PRESETS
    server = advisor.create_workbench_server(
        model=profile, chip="tpu7x", host="127.0.0.1", port=0
    )
    host = str(server.server_address[0])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        perfetto_bytes = json.dumps(
            _build_perfetto_trace(synthetic_default=True)
        ).encode("utf-8")
        cal_status, cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "cfg_trace.json",
                "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
            },
        )
        assert cal_status == HTTP_STATUS_OK
        cal_meas = _expect_dict(cal_body["measurements"])
        assert "launch_gap_us" in cal_meas
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    with pytest.raises(SystemExit, match=r"^2$") as exc_info:
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--config",
                str(hf_cfg_path),
            ]
        )
    assert exc_info.value.code == ARGPARSE_USAGE_EXIT_CODE
    assert "not allowed with argument --model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("empty_flag", "error_pattern"),
    [
        pytest.param("--model", r"^--model must not be empty$", id="empty-model"),
        pytest.param(
            "--config", r"^--config path must not be empty$", id="empty-config"
        ),
        pytest.param("--hf-repo", r"^--hf-repo must not be empty$", id="empty-hf-repo"),
    ],
)
def test_serve_cli_rejects_empty_source_flag(
    empty_flag: str,
    error_pattern: str,
) -> None:
    """Verify `advisor serve` rejects empty model/config/hf-repo flags."""
    with pytest.raises(errors.MegakernelConfigError, match=error_pattern):
        advisor.main(["serve", empty_flag, ""])


def _ipv6_loopback_available() -> bool:
    """Return True when the local network stack supports binding `::1`."""
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


def test_serve_ipv6_loopback_address_family_and_url_formatting() -> None:
    """Verify `::1` uses AF_INET6 socket family and bracketed browser URL."""
    assert "MAX_TCP_PORT" in advisor.serve.__all__
    assert validate_loopback_host("::1") == "::1"
    assert _select_server_class("::1").address_family == socket.AF_INET6
    assert _select_server_class("127.0.0.1").address_family == socket.AF_INET
    assert (
        _format_server_url("::1", TEST_IPV6_PORT) == f"http://[::1]:{TEST_IPV6_PORT}/"
    )
    assert (
        _format_server_url("127.0.0.1", TEST_IPV6_PORT)
        == f"http://127.0.0.1:{TEST_IPV6_PORT}/"
    )
    if not _ipv6_loopback_available():
        ipv6_err_re = (
            r"(?:Cannot assign|Address family|not supported|Invalid|Permission|Network)"
        )
        with pytest.raises(OSError, match=ipv6_err_re):
            advisor.create_workbench_server(model="qwen3.5-397b", host="::1", port=0)
        return
    server = advisor.create_workbench_server(model="qwen3.5-397b", host="::1", port=0)
    bound_host = str(server.server_address[0])
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, html_text = _get_text(bound_host, bound_port, "/")
        assert status == HTTP_STATUS_OK
        assert 'id="advisor-data"' in html_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_serve_measurements_chip_scope_and_workbench_html_propagation(
    tmp_path: Path,
) -> None:
    """Verify chip-scoped measurement checks and calibrated HTML seed propagation."""
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"No bundled architectural priors found for chip 'v6e'",
    ):
        advisor.create_workbench_server(
            model="qwen3.5-397b",
            chip="v6e",
            options=advisor.serve.WorkbenchServerOptions(measurements="bundled"),
        )

    bundled_html_path = tmp_path / "bundled_workbench.html"
    assert (
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--measurements",
                "bundled",
                "--export-html",
                str(bundled_html_path),
            ]
        )
        == 0
    )
    bundled_match = ADVISOR_DATA_RE.search(
        bundled_html_path.read_text(encoding="utf-8")
    )
    assert bundled_match is not None
    bundled_seed = json.loads(bundled_match.group(1))
    assert bundled_seed["default_eval"] == bundled_seed["regime_evals"][0]
    bundled_lg = bundled_seed["default_eval"]["report"]["metrics"]["launch_gap_us"]
    assert bundled_lg["value"] == 1.0
    assert "tpu7x_reference_priors" in bundled_lg["source"]

    xplane_path = tmp_path / "calibrated.xplane.pb"
    xplane_path.write_bytes(_build_xplane_bytes(synthetic_default=True))
    calibrated_json_path = tmp_path / "calibrated.json"
    advisor.calibrate_trace(
        xplane_path,
        calibrated_json_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )

    wb_html_path = tmp_path / "calibrated_workbench.html"
    serve_html_path = tmp_path / "calibrated_serve.html"
    assert (
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--regime-sweep",
                "--measurements",
                str(calibrated_json_path),
                "--workbench-html",
                str(wb_html_path),
            ]
        )
        == 0
    )
    assert (
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--measurements",
                str(calibrated_json_path),
                "--export-html",
                str(serve_html_path),
            ]
        )
        == 0
    )

    for html_path in (wb_html_path, serve_html_path):
        match = ADVISOR_DATA_RE.search(html_path.read_text(encoding="utf-8"))
        assert match is not None
        seed = json.loads(match.group(1))
        regime_evals = _expect_list(seed["regime_evals"])
        assert regime_evals
        assert seed["default_eval"] == regime_evals[0]
        assert seed["default_eval"]["report"]["metrics"]["launch_gap_us"]["tag"] == (
            "MEASURED"
        )
        for raw_entry in regime_evals:
            entry_dict = _expect_dict(raw_entry)
            assert "zero_floor_report" not in entry_dict
            report = _expect_dict(entry_dict["report"])
            metrics_map = _expect_dict(report["metrics"])
            launch_metric = _expect_dict(metrics_map["launch_gap_us"])
            vmem_budget = report["vmem_budget_mib"]
            per_tok_vmem = report["per_token_vmem_bytes"]
            assert launch_metric["tag"] == "MEASURED"
            assert type(vmem_budget) is float or type(vmem_budget) is int
            assert type(per_tok_vmem) is int
            assert vmem_budget > 0.0
            assert per_tok_vmem >= 0


@pytest.mark.parametrize(
    ("payload", "error_fragment"),
    [
        pytest.param({"eta_dense": 0.0}, "EfficiencySpec.eta_dense", id="zero-eta"),
        pytest.param(
            {"batch": INVALID_BATCH_FLOAT},
            "batch must be an integer",
            id="float-batch",
        ),
        pytest.param(
            {"vmem_alias": "false"},
            "vmem_alias must be a boolean",
            id="string-bool",
        ),
        pytest.param({"phase": ""}, "Unsupported phase", id="empty-phase"),
        pytest.param(
            {"dispatch_regime": ""},
            "Unsupported dispatch_regime",
            id="empty-dispatch-regime",
        ),
        pytest.param(
            {"tiles": {"bad": 1}},
            "WorkloadSpec.tiles must be None or Tiles",
            id="invalid-tiles",
        ),
    ],
)
def test_serve_api_rejects_invalid_json_types_and_zero_efficiencies(
    payload: dict[str, object],
    error_fragment: str,
) -> None:
    """Verify `POST /api/advise` fails closed on invalid JSON payload fields."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, body = _post_json(host, port, "/api/advise", payload)
        assert status == HTTP_STATUS_BAD_REQUEST
        assert error_fragment in str(body["error"])


def test_coerce_workload_preserves_valid_tiles() -> None:
    """Verify workload mapping parser preserves valid `Tiles` instances."""
    default_tiles = Tiles()
    coerced = advisor.specs.workload_spec_from_mapping(
        {"phase": "decode", "batch": 8, "tiles": default_tiles}
    )
    assert coerced.tiles is default_tiles
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    payload = advisor.workbench.evaluate_workbench_payload(
        profile, {"phase": "decode", "batch": 8, "tiles": default_tiles}, chip_spec
    )
    assert set(payload) == {"report", "waterfall"}
    expected_bars = advisor.workbench.compute_waterfall_bars(
        advisor.advise(profile, coerced, chip_spec)
    )
    assert payload["waterfall"] == dataclasses.asdict(expected_bars)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {
                "phase": "prefill",
                "dp": DP_PREFILL_SIZE,
                "tp": TP_PREFILL_SIZE,
                "ep": EP_PREFILL_SIZE,
            },
            id="prefill-dp2",
        ),
        pytest.param(
            {
                "phase": "verify",
                "dp": 1,
                "tp": EP_PREFILL_SIZE,
                "ep": EP_PREFILL_SIZE,
                "spec_tokens": 0,
            },
            id="verify-spec0",
        ),
    ],
)
def test_phase_map_supports_dp_gt_1_prefill_and_verify(
    payload: dict[str, object],
) -> None:
    """Verify `POST /api/phase_map` succeeds without invalid cells on prefill/verify."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        status, response_body = _post_json(host, port, "/api/phase_map", payload)
        assert status == HTTP_STATUS_OK
        cells = _expect_list(response_body["cells"])
        assert cells
        for raw_cell in cells:
            cell_dict = _expect_dict(raw_cell)
            assert not str(cell_dict["verdict"]).startswith("invalid_config(")


def test_workbench_html_escapes_script_breakout_and_html_comments() -> None:
    """Verify `render_workbench_html` escapes `</script>` and `<!--` in seed JSON."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = dataclasses.replace(
        advisor.advise_regimes(profile, chip_spec),
        model="evil</script><!--<script>",
    )
    html_text = advisor.render_workbench_html(profile, chip_spec, sweep, mode="static")
    match = ADVISOR_DATA_RE.search(html_text)
    assert match is not None
    raw_seed = match.group(1)
    assert "</script>" not in raw_seed.lower()
    assert "<!--" not in raw_seed
    decoded = json.loads(raw_seed)
    assert decoded["model"] == "evil</script><!--<script>"


def _assert_workbench_ui_strings(wb_html: str) -> None:
    """Assert JS Waterfall, arena/label/swap wiring, and theme CSS contracts."""
    css_source = advisor.assets.load_workbench_css()
    assert ":root[data-theme-light]" in css_source
    assert ":root[data-theme-light]" in wb_html

    js_source = advisor.assets.load_workbench_js()
    for token in (
        "Launch, Host & Fill/Drain Delta",
        "host_head_us",
        "Overlap / Parallelism Delta",
        "netD - rawSum",
        'viewBox="0 0 760 162"',
        'y2="154"',
        "core_support",
        "core_ready_scope",
        "core_blockers",
        "rep.binding_unit",
        "wbOnArenaScope",
        "syncArenaScope",
        "lbl-phase",
        "lbl-dma",
        "lbl-alias",
        "syncFromRegime(S.pinA)",
    ):
        assert token in js_source
    assert "mxu" not in js_source.lower()
    arena_match = re.search(
        r"function renderArena\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert arena_match is not None
    assert "|| rep.recommended_scope" not in arena_match.group(1)
    assert "|| 'none'" not in js_source
    assert 'onchange="wbOnArenaScope()"' in wb_html
    context_input_match = re.search(r'<input[^>]*id="ctl-context"[^>]*/?>', wb_html)
    assert context_input_match is not None
    assert 'step="1"' in context_input_match.group(0)
    waterfall_match = re.search(
        r"function renderWaterfall\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert waterfall_match is not None
    waterfall_body = waterfall_match.group(1)
    assert "evA.waterfall" in waterfall_body
    single_regime_branch = waterfall_body.split("} else {", 1)[0]
    assert "evA.waterfall" in single_regime_branch
    for waterfall_field in (
        "target_scope",
        "baseline_scope",
        "compute_delta",
        "hbm_delta",
        "comm_delta",
        "host_head_delta",
        "overlap_delta",
        "net_delta",
    ):
        assert waterfall_field in single_regime_branch
    assert "scA.compute_us - scB.compute_us" not in single_regime_branch
    assert re.search(
        r"S\.phaseMapMode\s*===\s*'core_ready'\s*\?\s*"
        r"c\.core_ready_scope\s*:\s*c\.recommended_scope",
        js_source,
    )
    select_match = re.search(
        r'<select[^>]*id="wb-phase-map-mode"[^>]*>(.*?)</select>',
        wb_html,
        re.DOTALL,
    )
    assert select_match is not None
    select_body = select_match.group(1)
    assert '<option value="recommended">Physics Winner</option>' in select_body
    assert '<option value="core_ready">Core-Ready Today</option>' in select_body
    assert "TOKENS/S/CHIP" in wb_html
    script_match = re.search(r"<script>\s*(.*?)\s*</script>", wb_html, re.DOTALL)
    assert script_match is not None
    page_script = script_match.group(1)
    assert "pm.token_grid" in page_script
    assert "pm.context_grid" in page_script


def test_workbench_waterfall_overlap_bar_and_core_ready_phase_map_mode() -> None:
    """Verify Core-Ready phase map, clean labels, and real outside-core blocker UI."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="static")
    _assert_workbench_ui_strings(wb_html)

    phase_map = advisor.workbench.build_phase_map_payload(profile, chip_spec, sweep)
    cells = _expect_list(phase_map["cells"])
    assert cells
    cell_dicts = [_expect_dict(raw_cell) for raw_cell in cells]
    for cell_dict in cell_dicts:
        assert {"core_ready_scope", "core_support", "core_blockers"} <= set(cell_dict)

    cell_small = next(
        cell
        for cell in cell_dicts
        if cell["tokens"] == QWEN_SMALL_BATCH and cell["context"] == QWEN_CONTEXT_4K
    )
    cell_high = next(
        cell
        for cell in cell_dicts
        if cell["tokens"] == QWEN_HIGH_TOKENS and cell["context"] == QWEN_CONTEXT_4K
    )
    assert cell_small["recommended_scope"] == "whole_step"
    assert cell_small["core_ready_scope"] == "whole_step"
    assert cell_small["core_support"] == "within_core_limits"
    assert cell_high["recommended_scope"] == "whole_step"
    assert cell_high["core_ready_scope"] == "per_op"
    assert cell_high["core_support"] == "outside_core_limits"

    matmul_entries, _ = _evaluate_sweep_workloads(
        profile,
        chip_spec,
        (
            (
                "Long Prefill (B=1, T=16384)",
                advisor.WorkloadSpec(
                    phase="prefill",
                    batch=1,
                    isl=QWEN_LONG_PREFILL_ISL,
                    osl=0,
                    tp=1,
                    ep=1,
                    pp=QWEN_PREFILL_PP_8,
                ),
                False,
            ),
        ),
        None,
    )
    prefill_entry = next(
        entry for entry in matmul_entries if entry.binding_unit == "matmul"
    )
    prefill_html = advisor.render_workbench_html(
        profile,
        chip_spec,
        dataclasses.replace(sweep, regimes=(prefill_entry,)),
        mode="static",
    )
    rendered_body = re.sub(
        r"<(style|script)\b[^>]*>.*?</\1>",
        "",
        prefill_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert "matmul" in rendered_body
    assert 'id="wb-kpi-bind">matmul<' in rendered_body
    assert "mxu" not in prefill_html.lower()
    prefill_seed_match = ADVISOR_DATA_RE.search(prefill_html)
    assert prefill_seed_match is not None
    assert "binding_unit_labels" not in json.loads(prefill_seed_match.group(1))

    empty_sweep = dataclasses.replace(sweep, regimes=())
    empty_html = advisor.render_workbench_html(profile, chip_spec, empty_sweep)
    empty_seed_match = ADVISOR_DATA_RE.search(empty_html)
    assert empty_seed_match is not None
    empty_default_rep = json.loads(empty_seed_match.group(1))["default_eval"]["report"]
    expected_tps = empty_default_rep["metrics"]["throughput_tok_s_per_chip"]["value"]
    assert f'id="wb-kpi-scope">{empty_default_rep["recommended_scope"]}<' in empty_html
    assert f'id="wb-kpi-tps">{expected_tps:.1f}<' in empty_html

    blocked_entry = next(
        entry
        for entry in sweep.regimes
        if entry.core_support == "outside_core_limits" and entry.core_blockers
    )
    outside_sweep = dataclasses.replace(sweep, regimes=(blocked_entry,))
    outside_html = advisor.render_workbench_html(profile, chip_spec, outside_sweep)
    expected_blockers = ", ".join(blocked_entry.core_blockers)
    assert f"Blocked: <code>{expected_blockers}</code>" in outside_html


def test_workbench_waterfall_bars_host_head_and_overlap() -> None:
    """Verify production 5-bar waterfall decomposition, host head, and overlap."""
    assert "compute_waterfall_bars" in advisor.workbench.__all__
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=QWEN_SMALL_BATCH,
        context=QWEN_CONTEXT_4K,
        tp=QWEN_TP_EP_8,
        ep=QWEN_TP_EP_8,
    )
    base_report = advisor.advise("qwen3.5-397b", base_workload, "tpu7x")
    base_fastest = next(
        scope_est
        for scope_est in base_report.scopes
        if scope_est.scope == base_report.recommended_scope
    )
    base_per_op = next(
        scope_est for scope_est in base_report.scopes if scope_est.scope == "per_op"
    )
    base_bars = advisor.workbench.compute_waterfall_bars(base_report)
    assert base_bars.target_scope == base_report.recommended_scope
    assert base_bars.baseline_scope == "per_op"
    assert base_bars.overlap_delta != 0.0
    assert base_bars.compute_delta == round(
        base_fastest.compute_us - base_per_op.compute_us, ROUND_US_DECIMALS
    )
    assert base_bars.hbm_delta == round(
        base_fastest.hbm_us - base_per_op.hbm_us, ROUND_US_DECIMALS
    )
    assert base_bars.comm_delta == round(
        base_fastest.comm_us - base_per_op.comm_us, ROUND_US_DECIMALS
    )
    assert base_bars.net_delta == round(
        base_fastest.step_bound_us - base_per_op.step_bound_us, ROUND_US_DECIMALS
    )

    host_report = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(
            base_workload,
            host_head_per_op_us=HOST_HEAD_PER_OP_US,
            host_head_fused_us=HOST_HEAD_FUSED_US,
            host_head_explicit=True,
        ),
        "tpu7x",
    )
    host_bars = advisor.workbench.compute_waterfall_bars(host_report)
    assert (
        host_bars.host_head_delta - base_bars.host_head_delta
        == HOST_HEAD_DELTA_EXPECTED_US
    )
    assert host_bars.net_delta - base_bars.net_delta == HOST_HEAD_DELTA_EXPECTED_US
    assert host_bars.compute_delta == base_bars.compute_delta
    assert host_bars.hbm_delta == base_bars.hbm_delta
    assert host_bars.comm_delta == base_bars.comm_delta

    calibrated_measurements = advisor.load_measurements(
        {
            "schema": "advisor.measurements.v1",
            "source": {"kind": "xplane", "file": "waterfall.xplane.pb"},
            "launch_gap_us": {"p50": 1.2, "p90": 1.5, "n": 20},
            "host_head_us": {
                "p50": CALIBRATED_HOST_HEAD_PER_OP_US,
                "p90": CALIBRATED_HOST_HEAD_PER_OP_US,
                "n": 20,
            },
        }
    )
    calibrated_report = advisor.advise(
        "qwen3.5-397b",
        base_workload,
        "tpu7x",
        measurements=calibrated_measurements,
    )
    calibrated_bars = advisor.workbench.compute_waterfall_bars(calibrated_report)
    assert calibrated_bars.host_head_delta != 0.0

    high_report = advisor.advise(
        "qwen3.5-397b",
        dataclasses.replace(base_workload, batch=QWEN_HIGH_TOKENS),
        "tpu7x",
    )
    compare_bars = advisor.workbench.compute_waterfall_bars(base_report, high_report)
    assert compare_bars.baseline_scope == high_report.recommended_scope

    for bars in (base_bars, host_bars, calibrated_bars, compare_bars):
        total = (
            bars.compute_delta
            + bars.hbm_delta
            + bars.comm_delta
            + bars.host_head_delta
            + bars.overlap_delta
        )
        assert abs(total - bars.net_delta) <= WATERFALL_RESIDUAL_TOL_US


def test_serve_flags_all_have_help() -> None:
    """Verify every `advisor serve` CLI flag exposes non-empty help text."""
    help_text = advisor.build_serve_arg_parser().format_help()
    usage_section = help_text.split("\n\n", 1)[0]
    _, _, options_tail = help_text.partition("\noptions:\n")
    assert options_tail
    usage_flags = {
        flag for flag in re.findall(r"--[a-z0-9-]+", usage_section) if flag != "--help"
    }
    assert usage_flags

    option_descriptions: dict[str, list[str]] = {}
    current_flags: list[str] = []
    for line in options_tail.splitlines():
        if line.startswith("  -"):
            spec_and_desc = re.split(r" {2,}", line.lstrip(), maxsplit=1)
            current_flags = re.findall(r"--[a-z0-9-]+", spec_and_desc[0])
            desc_text = spec_and_desc[1].strip() if len(spec_and_desc) > 1 else ""
            for flag in current_flags:
                option_descriptions[flag] = [desc_text] if desc_text else []
        elif current_flags and line.startswith("    ") and line.strip():
            for flag in current_flags:
                option_descriptions[flag].append(line.strip())
        else:
            current_flags = []

    missing_help = sorted(
        flag for flag in usage_flags if not option_descriptions.get(flag)
    )
    assert missing_help == []


def test_main_help_lists_serve_subcommand() -> None:
    """Verify main parser help output documents the `serve` subcommand."""
    help_text = advisor.build_parser().format_help()
    assert "serve" in help_text


@pytest.mark.parametrize(
    ("extra_flags", "expected_flag"),
    [
        pytest.param(["--batch", "4"], "--batch", id="batch"),
        pytest.param(
            ["--search-layer-groups"], "--search-layer-groups", id="search-layer-groups"
        ),
    ],
)
def test_workbench_html_alone_rejects_single_run_flags(
    extra_flags: list[str],
    expected_flag: str,
    tmp_path: Path,
) -> None:
    """Verify `--workbench-html` alone fails closed on single-run flags."""
    workbench_html = tmp_path / "blocked_single_run.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"--workbench-html.*{re.escape(expected_flag)}",
    ):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--workbench-html",
                str(workbench_html),
                *extra_flags,
            ]
        )
    assert not workbench_html.exists()


def test_workbench_html_alone_rejects_unresolved(tmp_path: Path) -> None:
    """Verify `--workbench-html` alone rejects `--unresolved` without sweep."""
    workbench_html = tmp_path / "blocked_unresolved.html"
    with pytest.raises(errors.MegakernelConfigError, match=r"--unresolved"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--workbench-html",
                str(workbench_html),
                "--unresolved",
            ]
        )
    assert not workbench_html.exists()


@pytest.mark.parametrize(
    ("extra_flags", "expected_flag"),
    [
        pytest.param(["--port", "8123"], "--port", id="port-custom"),
        pytest.param(["--port", str(DEFAULT_SERVE_PORT)], "--port", id="port-default"),
        pytest.param(["--port", "-1"], "--port", id="port-negative"),
        pytest.param(["--pp", "1"], "--pp", id="pp-default"),
        pytest.param(["--pp", "2"], "--pp", id="pp-custom"),
        pytest.param(["--no-browser"], "--no-browser", id="no-browser"),
        pytest.param(["--host", "localhost"], "--host", id="host-localhost"),
        pytest.param(["--host", DEFAULT_SERVE_HOST], "--host", id="host-default"),
        pytest.param(
            ["--host", f" {DEFAULT_SERVE_HOST} "], "--host", id="host-padded-default"
        ),
        pytest.param(["--host", "203.0.113.10"], "--host", id="host-public-ip"),
    ],
)
def test_serve_export_html_rejects_server_flags(
    extra_flags: list[str],
    expected_flag: str,
    tmp_path: Path,
) -> None:
    """Verify `serve --export-html` rejects server-only flags."""
    blocked_html = tmp_path / "blocked_serve_export.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=rf"--export-html.*{re.escape(expected_flag)}",
    ):
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--export-html",
                str(blocked_html),
                *extra_flags,
            ]
        )
    assert not blocked_html.exists()


def test_serve_export_html_succeeds_without_server_flags(tmp_path: Path) -> None:
    """Verify `serve --export-html` succeeds when server-only flags are omitted."""
    valid_html = tmp_path / "valid_serve_export.html"
    exit_code = advisor.main(
        [
            "serve",
            "--model",
            "qwen3.5-397b",
            "--export-html",
            str(valid_html),
        ]
    )
    assert exit_code == 0
    assert valid_html.is_file()


def test_workbench_html_alone_accepts_no_deployment_preset(tmp_path: Path) -> None:
    """Verify `--workbench-html` alone accepts `--no-deployment-preset`."""
    workbench_html = tmp_path / "workbench_no_preset.html"
    exit_code = advisor.main(
        [
            "--model",
            "qwen3.5-397b",
            "--workbench-html",
            str(workbench_html),
            "--no-deployment-preset",
        ]
    )
    assert exit_code == 0
    assert workbench_html.is_file()
    match = ADVISOR_DATA_RE.search(workbench_html.read_text(encoding="utf-8"))
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    assert seed["mode"] == "static"


@pytest.mark.parametrize(
    ("model_slug", "label_prefix"),
    [
        pytest.param("qwen3.5-397b", "Mixed Decode+Prefill", id="qwen-mixed"),
        pytest.param("kimi-k3", "Mixed Decode+Prefill", id="kimi-mixed"),
        pytest.param("glm-5.2", "Mixed Decode+Prefill", id="glm-mixed"),
        pytest.param("kimi-k3", "Chunked Prefill", id="kimi-chunked-prefill"),
        pytest.param("kimi-k3", "Long Prefill", id="kimi-long-prefill"),
        pytest.param("kimi-k3", "Preset Prefill Window (W=512)", id="kimi-window-512"),
    ],
)
def test_serve_api_advise_roundtrips_serialized_regime_workloads(
    model_slug: str,
    label_prefix: str,
) -> None:
    """Verify `workload_spec_from_serialized` and `/api/advise` keep fields."""
    sweep = advisor.advise_regimes(
        model_slug,
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(vmem_fit_headroom=True)
        ),
    )
    entry = next(
        regime for regime in sweep.regimes if regime.label.startswith(label_prefix)
    )
    parsed_workload = specs.workload_spec_from_serialized(entry.workload)
    raw_groups = _expect_list(entry.workload["layer_groups"])
    assert parsed_workload.chunk_size == entry.workload["chunk_size"]
    assert parsed_workload.layer_groups == tuple(raw_groups)
    assert parsed_workload.moe_mode == entry.workload["moe_mode"]
    assert parsed_workload.moe_mode_explicit is entry.workload["moe_mode_explicit"]
    assert parsed_workload.vmem_fit_headroom is True
    assert parsed_workload.prefix_hit_rate == entry.workload["prefix_hit_rate"]
    assert parsed_workload.dispatch_regime == "auto"

    with _running_workbench_server(model_slug=model_slug) as (host, port):
        status, response_body = _post_json(host, port, "/api/advise", entry.workload)
        assert status == HTTP_STATUS_OK
        assert set(response_body) == {"report", "waterfall"}
        report = _expect_dict(response_body["report"])
        waterfall = _expect_dict(response_body["waterfall"])
        assert waterfall["target_scope"] == report["recommended_scope"]
        assert waterfall["baseline_scope"] == "per_op"
        assert report["recommended_scope"] == entry.recommended_scope
        assert report["active_tokens"] == entry.active_tokens
        scopes_list = _expect_list(report["scopes"])
        scope_dicts = [_expect_dict(item) for item in scopes_list]
        scope_match = next(
            scope_dict
            for scope_dict in scope_dicts
            if scope_dict["scope"] == entry.recommended_scope
        )
        assert scope_match["step_bound_us"] == entry.step_bound_us


def test_workbench_js_pin_regime_preserves_eval_and_threads_workload_fields() -> None:
    """Verify `wbPinRegime` avoids `requestAdvise` and threads all regime fields."""
    js_source = advisor.assets.load_workbench_js()
    pin_match = re.search(
        r"window\.wbPinRegime\s*=\s*\([^)]*\)\s*=>\s*\{(.*?)\n  \};",
        js_source,
        re.DOTALL,
    )
    assert pin_match is not None
    assert "requestAdvise" not in pin_match.group(1)

    sync_match = re.search(
        r"function syncFromRegime\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert sync_match is not None
    sync_body = sync_match.group(1)
    assert "w.phase === 'prefill' || w.phase === 'mixed'" in sync_body
    assert "w.dispatch_regime" in sync_body

    read_match = re.search(
        r"function readPayload\(\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert read_match is not None
    read_body = read_match.group(1)
    assert "phase === 'prefill' || phase === 'mixed'" in read_body
    assert "CONTROL_SCHEMA.pinned_fields" in read_body
    for field_name in ("chunk_size", "layer_groups", "dispatch_regime"):
        assert field_name in read_body
    pinned_schema_fields = {
        field for field, _ in specs.workload_control_schema()["pinned_fields"]
    }
    for field_name in (
        "moe_mode",
        "moe_mode_explicit",
        "vmem_fit_headroom",
        "prefix_hit_rate",
        "op_overhead_us",
    ):
        assert field_name in pinned_schema_fields


def test_run_workbench_server_logs_bound_url_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `run_workbench_server` prints bound URL to stderr and not stdout."""

    def _stop_after_bind(server: ThreadingHTTPServer) -> None:
        """Verify ephemeral port binding before exiting `serve_forever` cleanly."""
        assert server.server_address[1] > 0
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", _stop_after_bind)
    exit_code = advisor.run_workbench_server(
        model="qwen3.5-397b",
        chip="tpu7x",
        options=advisor.WorkbenchServerOptions(
            host="127.0.0.1",
            port=0,
            open_browser=False,
        ),
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert re.fullmatch(
        r"Megakernel advisor workbench listening at http://127\.0\.0\.1:\d+/\n",
        captured.err,
    )


def _send_raw_request(
    address: tuple[str, int],
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Send an HTTP request with explicit headers and return `(status, body)`."""
    connect_host, port = address
    conn = http.client.HTTPConnection(connect_host, port, timeout=15.0)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def test_serve_rejects_foreign_host_header_with_403() -> None:
    """Verify `GET` and `POST` refuse foreign `Host` headers with HTTP 403 JSON."""
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        get_status, get_body = _send_raw_request(
            (host, port),
            "GET",
            "/",
            headers={"Host": f"evil.attacker.example:{port}"},
        )
        assert get_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(get_body)

        post_status, post_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/advise",
            body=b'{"phase": "decode", "batch": 4}',
            headers={
                "Host": f"evil.attacker.example:{port}",
                "Content-Type": "application/json",
            },
        )
        assert post_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(post_body)

        mismatch_status, mismatch_body = _send_raw_request(
            (host, port),
            "GET",
            "/",
            headers={"Host": f"localhost:{port}"},
        )
        assert mismatch_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(mismatch_body)


def test_serve_rejects_foreign_origin_and_non_json_post_leaving_state_unchanged() -> (
    None
):
    """Verify foreign `Origin` (403) and non-JSON `POST` (415) do not mutate state."""
    cal_doc = {
        "schema": "vllm_torchtpu.megakernel.advisor.measurements.v1",
        "source": "trace:evil.json",
        "launch_overhead_us": 12.3,
    }
    cal_payload = json.dumps(
        {
            "filename": "evil.json",
            "content_base64": base64.b64encode(
                json.dumps(cal_doc).encode("utf-8")
            ).decode("ascii"),
        }
    ).encode("utf-8")
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        csrf_status, csrf_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/calibrate",
            body=cal_payload,
            headers={
                "Host": f"{host}:{port}",
                "Origin": "https://evil.attacker.example",
                "Content-Type": "text/plain",
            },
        )
        assert csrf_status == HTTP_STATUS_FORBIDDEN
        assert "error" in json.loads(csrf_body)

        plain_status, plain_body = _send_raw_request(
            (host, port),
            "POST",
            "/api/calibrate",
            body=cal_payload,
            headers={
                "Host": f"{host}:{port}",
                "Content-Type": "text/plain",
            },
        )
        assert plain_status == HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE
        assert "error" in json.loads(plain_body)

        adv_status, adv_body = _post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode", "batch": 8, "context": 4096},
        )
        assert adv_status == HTTP_STATUS_OK
        report = _expect_dict(adv_body["report"])
        metrics = _expect_dict(report["metrics"])
        launch_metric = _expect_dict(metrics["launch_gap_us"])
        assert launch_metric["tag"] != "MEASURED"


def test_serve_accepts_same_origin_requests_across_routes_and_loopback_hosts() -> None:
    """Verify same-origin `GET` and `POST` routes succeed across loopback hosts."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    cal_payload = json.dumps(
        {
            "filename": "same_origin.json",
            "content_base64": base64.b64encode(perfetto_bytes).decode("ascii"),
        }
    ).encode("utf-8")

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        origin = f"http://{host}:{port}"
        for get_route in ("/", "/index.html"):
            get_status, html_text = _send_raw_request(
                (host, port),
                "GET",
                get_route,
                headers={"Host": f"{host}:{port}", "Origin": origin},
            )
            assert get_status == HTTP_STATUS_OK
            assert 'id="advisor-data"' in html_text

        for route, body in (
            ("/api/advise", b'{"phase": "decode", "batch": 8, "context": 4096}'),
            ("/api/phase_map", b'{"phase": "decode"}'),
            ("/api/calibrate", cal_payload),
        ):
            post_status, post_body = _send_raw_request(
                (host, port),
                "POST",
                route,
                body=body,
                headers={
                    "Host": f"{host}:{port}",
                    "Origin": origin,
                    "Content-Type": "application/json",
                },
            )
            assert post_status == HTTP_STATUS_OK
            assert "error" not in json.loads(post_body)

    localhost_server = advisor.create_workbench_server(
        model="qwen3.5-397b", chip="tpu7x", host="localhost", port=0
    )
    localhost_port = localhost_server.server_address[1]
    localhost_thread = threading.Thread(
        target=localhost_server.serve_forever, daemon=True
    )
    localhost_thread.start()
    try:
        local_status, _ = _send_raw_request(
            ("localhost", localhost_port),
            "GET",
            "/",
            headers={
                "Host": f"localhost:{localhost_port}",
                "Origin": f"http://localhost:{localhost_port}",
            },
        )
        assert local_status == HTTP_STATUS_OK
    finally:
        localhost_server.shutdown()
        localhost_server.server_close()
        localhost_thread.join(timeout=5.0)

    if _ipv6_loopback_available():
        v6_server = advisor.create_workbench_server(
            model="qwen3.5-397b", chip="tpu7x", host="::1", port=0
        )
        v6_port = v6_server.server_address[1]
        v6_thread = threading.Thread(target=v6_server.serve_forever, daemon=True)
        v6_thread.start()
        try:
            v6_status, _ = _send_raw_request(
                ("::1", v6_port),
                "POST",
                "/api/advise",
                body=b'{"phase": "decode", "batch": 4}',
                headers={
                    "Host": f"[::1]:{v6_port}",
                    "Origin": f"http://[::1]:{v6_port}",
                    "Content-Type": "application/json",
                },
            )
            assert v6_status == HTTP_STATUS_OK
        finally:
            v6_server.shutdown()
            v6_server.server_close()
            v6_thread.join(timeout=5.0)


def test_workbench_payload_single_pass_dynamic_vmem_fits_budget_on_presets() -> None:
    """Verify single-pass scopes keep static + dynamic VMEM within budget."""
    for chip_name in ("tpu7x", "v6e"):
        chip_spec = advisor.resolve_chip_spec(chip_name)
        for model_slug in sorted(advisor.MODEL_PRESETS):
            profile = advisor.resolve_model_profile(model_slug)
            sweep = advisor.advise_regimes(profile, chip_spec)
            for regime_entry in sweep.regimes:
                payload = advisor.workbench.evaluate_workbench_payload(
                    profile, regime_entry.workload, chip_spec
                )
                report = _expect_dict(payload["report"])
                budget_mib = float(cast("float", report["vmem_budget_mib"]))
                scopes_seq = cast("tuple[object, ...]", report["scopes"])
                assert type(scopes_seq) is tuple
                for raw_scope in scopes_seq:
                    scope_dict = _expect_dict(raw_scope)
                    assert "vmem_dynamic_mib" in scope_dict
                    if scope_dict["num_vmem_splits"] == 1:
                        static_mib = float(cast("float", scope_dict["vmem_static_mib"]))
                        dynamic_mib = float(
                            cast("float", scope_dict["vmem_dynamic_mib"])
                        )
                        assert static_mib + dynamic_mib <= budget_mib


def test_workbench_js_reads_scope_vmem_dynamic_mib_for_arena() -> None:
    """Verify `per_op` and tiled dynamic VMEM values and `renderArena` wiring."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    decode_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=512,
        tp=8,
        ep=8,
        dcp=4,
        vmem_fit_headroom=True,
    )
    decode_payload = advisor.workbench.evaluate_workbench_payload(
        profile, decode_workload, chip_spec
    )
    decode_report = _expect_dict(decode_payload["report"])
    decode_scopes = {
        str(scope_map["scope"]): scope_map
        for raw_item in cast("tuple[object, ...]", decode_report["scopes"])
        if (scope_map := _expect_dict(raw_item))
    }
    assert decode_scopes["per_op"]["vmem_dynamic_mib"] == pytest.approx(8.0)

    prefill_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=4096,
        chunk_size=4096,
        tp=1,
        ep=1,
        pp=8,
        vmem_fit_headroom=True,
    )
    prefill_payload = advisor.workbench.evaluate_workbench_payload(
        profile, prefill_workload, chip_spec
    )
    prefill_report = _expect_dict(prefill_payload["report"])
    prefill_scopes = {
        str(scope_map["scope"]): scope_map
        for raw_item in cast("tuple[object, ...]", prefill_report["scopes"])
        if (scope_map := _expect_dict(raw_item))
    }
    assert prefill_scopes["per_op"]["vmem_dynamic_mib"] == pytest.approx(52.0)
    single_layer_static = float(
        cast("float", prefill_scopes["single_layer"]["vmem_static_mib"])
    )
    single_layer_dynamic = float(
        cast("float", prefill_scopes["single_layer"]["vmem_dynamic_mib"])
    )
    assert single_layer_static + single_layer_dynamic <= float(
        cast("float", prefill_report["vmem_budget_mib"])
    )

    js_source = advisor.assets.load_workbench_js()
    arena_match = re.search(
        r"function renderArena\([^)]*\)\s*\{(.*?)\n  \}",
        js_source,
        re.DOTALL,
    )
    assert arena_match is not None
    arena_body = arena_match.group(1)
    assert "sc.vmem_dynamic_mib" in arena_body
    assert "per_token_vmem_bytes" not in arena_body


def test_phase_map_cell_parameters_reproduce_active_tokens_and_scope() -> None:
    """Verify stored phase-map cell parameters reproduce tokens and verdict scope."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    configs = (
        advisor.WorkloadSpec(phase="decode", tp=4, ep=8, dp=2),
        advisor.WorkloadSpec(phase="verify", tp=4, ep=8, dp=2, spec_tokens=3),
        advisor.WorkloadSpec(phase="prefill", tp=4, ep=8, dp=2, pcp=2),
        advisor.WorkloadSpec(phase="mixed", tp=4, ep=8, dp=2, pcp=2),
    )
    for base_workload in configs:
        phase_map = advisor.workbench.build_phase_map_payload(
            profile,
            chip_spec,
            sweep,
            options=advisor.workbench.PhaseMapOptions(
                phase=base_workload.phase,
                base_workload=base_workload,
            ),
        )
        for raw_cell in _expect_list(phase_map["cells"]):
            cell_dict = _expect_dict(raw_cell)
            cell_workload = dataclasses.replace(
                base_workload,
                batch=int(cast("int", cell_dict["batch"])),
                isl=int(cast("int", cell_dict["isl"])),
                context=int(cast("int", cell_dict["context"])),
                chunk_size=int(cast("int", cell_dict["chunk_size"])),
                spec_tokens=int(cast("int", cell_dict["spec_tokens"])),
            )
            direct_report = advisor.advise(profile, cell_workload, chip_spec)
            assert direct_report.active_tokens == cell_dict["active_tokens"]
            assert direct_report.recommended_scope == cell_dict["recommended_scope"]


def test_workbench_js_phase_cell_click_loads_cell_workload_parameters() -> None:
    """Verify `wbSelectPhaseCell` consumes stored cell workload parameters."""
    js_source = advisor.assets.load_workbench_js()
    click_match = re.search(
        r"window\.wbSelectPhaseCell\s*=\s*\([^)]*\)\s*=>\s*\{(.*?)\n  \};",
        js_source,
        re.DOTALL,
    )
    assert click_match is not None
    click_body = click_match.group(1)
    for field_name in (
        "S.phaseMap",
        "cell.batch",
        "cell.isl",
        "cell.chunk_size",
        "cell.spec_tokens",
        "S.phaseMapRequest",
    ):
        assert field_name in click_body
    assert "S.phaseMapRequest = payload" in js_source


def test_mixed_phase_map_keeps_active_tokens_bounded_and_matches_advise() -> None:
    """Verify mixed phase-map cells stay inside T=2..512 without 4096 inflation."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    for spec_tokens in (0, 3):
        base_workload = advisor.WorkloadSpec(
            phase="mixed", tp=8, ep=8, dp=2, spec_tokens=spec_tokens
        )
        payload = advisor.workbench.build_phase_map_payload(
            profile,
            chip_spec,
            sweep,
            options=advisor.workbench.PhaseMapOptions(
                phase="mixed", base_workload=base_workload
            ),
        )
        for raw_cell in _expect_list(payload["cells"]):
            cell = _expect_dict(raw_cell)
            tokens_val = cast("int", cell["tokens"])
            active_tokens = cast("int", cell["active_tokens"])
            assert "fastest_scope" not in cell
            assert tokens_val >= MIN_MIXED_GRID_TOKENS
            if spec_tokens == 0:
                assert active_tokens == tokens_val
            else:
                assert tokens_val <= active_tokens <= max(tokens_val, spec_tokens + 2)
            assert active_tokens < MAX_MIXED_ACTIVE_TOKENS
            direct = advisor.advise(
                profile,
                dataclasses.replace(
                    base_workload,
                    batch=cast("int", cell["batch"]),
                    isl=cast("int", cell["isl"]),
                    context=cast("int", cell["context"]),
                    chunk_size=cast("int", cell["chunk_size"]),
                    spec_tokens=cast("int", cell["spec_tokens"]),
                ),
                chip_spec,
            )
            assert direct.active_tokens == active_tokens
            assert direct.recommended_scope == cell["recommended_scope"]


def test_serve_api_calibrate_supports_pp_and_rejects_invalid_pp() -> None:
    """Verify `/api/calibrate` forwards `pp` and rejects invalid `pp < 1`."""
    with pytest.raises(errors.MegakernelConfigError, match="pp must be >= 1"):
        advisor.serve.WorkbenchServerOptions(pp=0)

    stage_layers = 8
    raw_bytes = _build_xplane_bytes(
        xla_module=_XlaModuleSpec(num_layers=stage_layers, num_ops_override=24)
    )
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        ok_status, ok_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {"filename": "pp8.xplane.pb", "content_base64": encoded, "pp": 8},
        )
        assert ok_status == HTTP_STATUS_OK
        meas = _expect_dict(ok_body["measurements"])
        source = _expect_dict(meas["source"])
        launch = _expect_dict(meas["launch_gap_us"])
        assert source["pp"] == CAL_PP_STAGE_COUNT
        assert launch["num_layers_norm"] == stage_layers

        bad_status, bad_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {"filename": "pp0.xplane.pb", "content_base64": encoded, "pp": 0},
        )
        assert bad_status == HTTP_STATUS_BAD_REQUEST
        assert "pp must be >= 1" in str(bad_body.get("error", ""))

    custom_profile = advisor.models.finalize_model_profile(
        advisor.ModelProfile(
            name="custom-dense-60l",
            num_layers=60,
            hidden_size=4096,
            intermediate_size=14336,
            num_attention_heads=32,
            num_kv_heads=8,
            head_dim=128,
        )
    )
    custom_server = advisor.create_workbench_server(
        model=custom_profile, chip="tpu7x", host="127.0.0.1", port=0
    )
    c_host = str(custom_server.server_address[0])
    c_port = custom_server.server_address[1]
    c_thread = threading.Thread(target=custom_server.serve_forever, daemon=True)
    c_thread.start()
    try:
        custom_status, custom_body = _post_json(
            c_host,
            c_port,
            "/api/calibrate",
            {"filename": "custom_pp8.xplane.pb", "content_base64": encoded, "pp": 8},
        )
        assert custom_status == HTTP_STATUS_OK
        custom_meas = _expect_dict(custom_body["measurements"])
        custom_source = _expect_dict(custom_meas["source"])
        custom_launch = _expect_dict(custom_meas["launch_gap_us"])
        assert custom_source["pp"] == CAL_PP_STAGE_COUNT
        assert custom_launch["num_layers_norm"] == stage_layers
    finally:
        custom_server.shutdown()
        custom_server.server_close()
        c_thread.join(timeout=5.0)


def test_workbench_ui_dma_buffers_tooltip_and_recommended_scope_contract(
    tmp_path: Path,
) -> None:
    """Verify DMA Buffers labels, tooltip tokens, and JS recommended_scope reads."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep)
    assert "DMA Buffers" in wb_html
    assert "2 buffers" in wb_html
    assert "3 buffers" in wb_html
    assert "DMA Slots" not in wb_html
    assert "2 slots" not in wb_html

    js_source = advisor.assets.load_workbench_js()
    assert "setTxt('lbl-dma', `${w.dma_buffers} buffers`);" in js_source
    dma_label_lines = [line for line in js_source.splitlines() if "lbl-dma" in line]
    assert dma_label_lines
    assert all("slots" not in line for line in dma_label_lines)
    assert "Active Tokens/Core: ${c.active_tokens}" in js_source
    assert "rep.recommended_scope" in js_source
    assert "repA.recommended_scope" in js_source
    assert "repB.recommended_scope" in js_source
    assert "fastest_scope" not in js_source

    mismatch_meas = tmp_path / "kimi_meas.json"
    mismatch_meas.write_text(
        json.dumps(
            {
                "schema": "advisor.measurements.v1",
                "source": {
                    "kind": "perfetto",
                    "file": "kimi.json",
                    "chip": "tpu7x",
                    "model": "kimi-k3",
                },
            }
        ),
        encoding="utf-8",
    )
    out_wb_html = tmp_path / "out_wb.html"
    with pytest.raises(errors.MegakernelConfigError, match=r"source\.model"):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--measurements",
                str(mismatch_meas),
                "--workbench-html",
                str(out_wb_html),
            ]
        )


def _select_pass_targets(
    eval_list: list[object],
) -> tuple[tuple[int, str], tuple[int, str, int]]:
    """Return `(single_pass, multi_pass)` scope targets from `eval_list`."""
    single_pass_target: tuple[int, str] | None = None
    multi_pass_target: tuple[int, str, int] | None = None
    for idx, raw_eval in enumerate(eval_list):
        report_dict = _expect_dict(_expect_dict(raw_eval)["report"])
        for raw_scope in _expect_list(report_dict["scopes"]):
            scope_dict = _expect_dict(raw_scope)
            if not scope_dict.get("feasible", False):
                continue
            splits = int(cast("int", scope_dict["num_vmem_splits"]))
            scope_name = str(scope_dict["scope"])
            if splits == 1 and single_pass_target is None:
                single_pass_target = (idx, scope_name)
            elif splits > 1 and multi_pass_target is None:
                multi_pass_target = (idx, scope_name, splits)
    assert single_pass_target is not None
    assert multi_pass_target is not None
    return single_pass_target, multi_pass_target


def _verify_pass_pluralization_gjs(
    js_bin: str,
    tmp_path: Path,
    seed: dict[str, object],
    js_source: str,
    targets: tuple[tuple[int, str], tuple[int, str, int]],
) -> None:
    """Execute `gjs` pass-pluralization assertions on `single` and `multi` regimes."""
    (single_idx, single_scope), (multi_idx, multi_scope, multi_splits) = targets
    driver_js = tmp_path / "gjs_driver.js"
    seed_json = json.dumps(seed)
    driver_js.write_text(
        "\n".join(
            [
                f"const SEED_TEXT = {json.dumps(seed_json)};",
                "const nodes = new Map();",
                "function mkNode(id) {",
                "  const n = {",
                "    id, textContent: '', innerHTML: '', value: '', max: '1024',",
                "    type: 'text', style: {}, dataset: {},",
                "    classList: { toggle: function () {} },",
                "  };",
                "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
                "  nodes.set(id, n);",
                "  return n;",
                "}",
                "var window = {};",
                "var document = {",
                "  getElementById: (id) => nodes.get(id) || mkNode(id),",
                "  querySelectorAll: () => [],",
                "  documentElement: { toggleAttribute: () => {} },",
                "};",
                "var setTimeout = (fn) => { fn(); return 1; };",
                "var clearTimeout = () => {};",
                "var navigator = {};",
                "var btoa = (s) => s;",
                js_source,
                f"window.wbPinRegime({single_idx}, 'A');",
                "document.getElementById('ctl-arena-scope').value =",
                f"  {json.dumps(single_scope)};",
                "window.wbOnArenaScope();",
                "const singleArena =",
                "  document.getElementById('wb-vmem-arena-svg').innerHTML;",
                "const singleTimeline =",
                "  document.getElementById('wb-scope-timeline-svg').innerHTML;",
                f"window.wbPinRegime({multi_idx}, 'A');",
                "document.getElementById('ctl-arena-scope').value =",
                f"  {json.dumps(multi_scope)};",
                "window.wbOnArenaScope();",
                "const multiArena =",
                "  document.getElementById('wb-vmem-arena-svg').innerHTML;",
                "const multiTimeline =",
                "  document.getElementById('wb-scope-timeline-svg').innerHTML;",
                "print(JSON.stringify({",
                "  singleArena, singleTimeline, multiArena, multiTimeline,",
                "}));",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    assert "1 pass)" in rendered["singleArena"]
    assert "1 pass<" in rendered["singleTimeline"]
    assert "1 passes" not in rendered["singleArena"]
    assert "1 passes" not in rendered["singleTimeline"]
    assert "1 passes" not in rendered["multiArena"]
    assert "1 passes" not in rendered["multiTimeline"]
    assert f"{multi_splits} passes)" in rendered["multiArena"]
    assert f"{multi_splits} passes<" in rendered["multiTimeline"]
    assert 'aria-label="On-Chip Scratchpad Floorplan"' in rendered["singleArena"]
    assert "VMEM" not in rendered["singleArena"]
    assert "VMEM" not in rendered["singleTimeline"]


def test_workbench_ui_scratchpad_labels_and_pass_pluralization(
    tmp_path: Path,
) -> None:
    """Verify scratchpad labels, provenance heading, and pass singular/plural copy."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep)

    assert "Proof-Ladder Inspector" not in wb_html
    assert "PROOF-LADDER" not in wb_html.upper()
    assert "Provenance Inspector" in wb_html
    for expected_label in (
        "Scratchpad Budget",
        "2. Scratchpad &amp; Runtime Priors",
        "Scratchpad Floorplan &amp; Waterfall",
        "<h2>On-Chip Scratchpad Floorplan</h2>",
    ):
        assert expected_label in wb_html
    for forbidden_label in (
        "VMEM Budget",
        "VMEM &amp; Runtime Priors",
        "VMEM Floorplan &amp; Waterfall",
        "VMEM Spatial Floorplan",
    ):
        assert forbidden_label not in wb_html
    for required_dom_id in (
        'id="ctl-vmem"',
        'id="lbl-vmem"',
        'id="wb-vmem-arena-svg"',
    ):
        assert required_dom_id in wb_html

    js_source = advisor.assets.load_workbench_js()
    assert 'aria-label="On-Chip Scratchpad Floorplan"' in js_source
    assert 'aria-label="VMEM Floorplan"' not in js_source
    assert "const passTxt =" in js_source
    assert "passTxt(sc.num_vmem_splits)" in js_source
    assert "passTxt(s.num_vmem_splits)" in js_source

    js_bin = _require_js_runtime()

    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    large_prefill_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(
                    phase="prefill",
                    batch=1,
                    isl=4096,
                    chunk_size=4096,
                    tp=8,
                    ep=8,
                ),
                chip_spec,
            )
        )
    )
    eval_list = list(_expect_list(seed["regime_evals"]))
    eval_list.append(large_prefill_eval)
    regime_list = list(_expect_list(seed["regimes"]))
    regime_list.append(large_prefill_eval["report"])
    seed["regime_evals"] = eval_list
    seed["regimes"] = regime_list
    _verify_pass_pluralization_gjs(
        js_bin, tmp_path, seed, js_source, _select_pass_targets(eval_list)
    )


def test_workbench_startup_measurements_shows_measured_inspector(
    tmp_path: Path,
) -> None:
    """Verify startup calibrated measurements populate seed, status, and inspector."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    cal_meas = advisor.specs.MeasurementsData(
        source_desc="trace:boot.xplane.pb",
        launch_gap_p50_us=1.2,
        launch_gap_p90_us=1.5,
        launch_gap_n=10,
    )
    sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(measurements=cal_meas),
    )
    wb_html = advisor.render_workbench_html(
        profile, chip_spec, sweep, measurements=cal_meas
    )
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    assert seed.get("measurements_source") == "trace:boot.xplane.pb"
    cal_div = wb_html.split('id="wb-cal-status"', 1)[1].split("</div>", 1)[0]
    assert "Status: calibrated (trace:boot.xplane.pb)" in cal_div
    assert "Status: hardware priors" not in cal_div

    js_source = advisor.assets.load_workbench_js()
    assert "DATA.measurements_source || null" in js_source

    js_bin = _require_js_runtime()
    driver_js = tmp_path / "gjs_startup_cal.js"
    driver_js.write_text(
        "\n".join(
            [
                f"const SEED_TEXT = {json.dumps(json.dumps(seed))};",
                "const nodes = new Map();",
                "function mkNode(id) {",
                "  const n = {",
                "    id, textContent: '', innerHTML: '', value: '', max: '1024',",
                "    type: 'text', style: {}, dataset: {},",
                "    classList: { toggle: function () {} },",
                "  };",
                "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
                "  nodes.set(id, n);",
                "  return n;",
                "}",
                "var window = {};",
                "var document = {",
                "  getElementById: (id) => nodes.get(id) || mkNode(id),",
                "  querySelectorAll: () => [],",
                "  documentElement: { toggleAttribute: () => {} },",
                "};",
                "var setTimeout = (fn) => { fn(); return 1; };",
                "var clearTimeout = () => {};",
                "var navigator = {};",
                "var btoa = (s) => s;",
                js_source,
                "print(JSON.stringify({",
                "  drawerHtml: document",
                "    .getElementById('wb-deriv-drawer').innerHTML,",
                "}));",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    drawer_html = rendered["drawerHtml"]
    assert "MEASURED" in drawer_html
    assert "trace:boot.xplane.pb" in drawer_html
    assert "ASSUMED" not in drawer_html
    assert "Hardware priors" not in drawer_html


def _run_pin_regime_upload_gjs(
    js_bin: str,
    tmp_path: Path,
    seed: dict[str, object],
    mock_responses: dict[str, object],
    expected_cal: tuple[str, float, float],
) -> None:
    """Execute `gjs` upload and prior-reset sequence against `wbPinRegime`."""
    meas_source, expected_launch, expected_floor = expected_cal
    js_source = advisor.assets.load_workbench_js()
    driver_js = tmp_path / "gjs_upload_pin.js"
    responses_json = json.dumps(mock_responses)
    driver_js.write_text(
        "\n".join(
            [
                f"const SEED_TEXT = {json.dumps(json.dumps(seed))};",
                f"const MOCK_RESPS = {responses_json};",
                "const nodes = new Map();",
                "function mkNode(id) {",
                "  const n = {",
                "    id, textContent: '', innerHTML: '', value: '', max: '1024',",
                "    type: 'text', style: {}, dataset: {},",
                "    classList: { toggle: function () {} },",
                "  };",
                "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
                "  nodes.set(id, n);",
                "  return n;",
                "}",
                "var window = {};",
                "var document = {",
                "  getElementById: (id) => nodes.get(id) || mkNode(id),",
                "  querySelectorAll: () => [],",
                "  documentElement: { toggleAttribute: () => {} },",
                "};",
                "var setTimeout = (fn) => { fn(); return 1; };",
                "var clearTimeout = () => {};",
                "var navigator = {};",
                "var btoa = (s) => s;",
                "let usePrior = false;",
                "var fetch = async (route, opts) => {",
                "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
                "  if (route === '/api/calibrate') {",
                "    usePrior = body.filename === 'prior.json';",
                "  }",
                "  const key = usePrior ? `${route}_prior` : route;",
                "  return { ok: true, json: async () => MOCK_RESPS[key] };",
                "};",
                js_source,
                "const byId = (id) => document.getElementById(id);",
                "const mockFile = {",
                "  name: 'live_cal.json',",
                "  arrayBuffer: async () => new Uint8Array([123, 125]).buffer,",
                "};",
                "const priorFile = {",
                "  name: 'prior.json',",
                "  arrayBuffer: async () => new Uint8Array([123, 125]).buffer,",
                "};",
                "(async () => {",
                "  await window.wbUploadCalibrationFile(mockFile);",
                "  window.wbPinRegime(1, 'A');",
                "  const calOut = {",
                "    calStatus: byId('wb-cal-status').textContent,",
                "    drawerHtml: byId('wb-deriv-drawer').innerHTML,",
                "    kpiFloor: byId('wb-kpi-floor').textContent,",
                "  };",
                "  await window.wbUploadCalibrationFile(priorFile);",
                "  const priorOut = {",
                "    calStatus: byId('wb-cal-status').textContent,",
                "    drawerHtml: byId('wb-deriv-drawer').innerHTML,",
                "  };",
                "  print(JSON.stringify({ calOut, priorOut }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    cal_out = rendered["calOut"]
    assert meas_source in cal_out["calStatus"]
    assert "MEASURED" in cal_out["drawerHtml"]
    assert meas_source in cal_out["drawerHtml"]
    assert f"launch={expected_launch:.2f}" in cal_out["drawerHtml"]
    assert f"floor={expected_floor:.2f}" in cal_out["drawerHtml"]
    assert f"{expected_floor:.1f} us" in cal_out["kpiFloor"]
    prior_out = rendered["priorOut"]
    assert prior_out["calStatus"] == "Status: hardware priors"
    assert "ASSUMED" in prior_out["drawerHtml"]
    assert "Hardware priors" in prior_out["drawerHtml"]
    assert "prior.json" not in prior_out["drawerHtml"]


def _dispatch_prior_calibration_routes(
    profile: advisor.ModelProfile,
    chip_spec: advisor.ChipSpec,
    reg0_workload: dict[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Dispatch `architectural_prior` calibration, advise, and phase_map routes."""
    prior_state = _WorkbenchServerState(profile, chip_spec)
    prior_payload = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "architectural_prior",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
        },
    }
    prior_status, prior_resp = _dispatch_post_route(
        prior_state,
        "/api/calibrate",
        {
            "filename": "prior.json",
            "content_base64": base64.b64encode(
                json.dumps(prior_payload).encode("utf-8")
            ).decode("ascii"),
        },
    )
    assert prior_status == HTTP_STATUS_OK
    assert prior_resp["measurements_source"] is None
    prior_adv_status, prior_adv_resp = _dispatch_post_route(
        prior_state, "/api/advise", reg0_workload
    )
    assert prior_adv_status == HTTP_STATUS_OK
    prior_pm_status, prior_pm_resp = _dispatch_post_route(
        prior_state, "/api/phase_map", reg0_workload
    )
    assert prior_pm_status == HTTP_STATUS_OK
    return prior_resp, prior_adv_resp, prior_pm_resp


def test_workbench_upload_refreshes_regime_evals_for_pin_regime(
    tmp_path: Path,
) -> None:
    """Verify `/api/calibrate` and `wbUploadCalibrationFile` refresh pinned regimes."""
    js_source = advisor.assets.load_workbench_js()
    pin_match = re.search(
        r"window\.wbPinRegime\s*=\s*\([^)]*\)\s*=>\s*\{(.*?)\n  \};",
        js_source,
        re.DOTALL,
    )
    assert pin_match is not None
    assert "requestAdvise" not in pin_match.group(1)
    assert "DATA.regime_evals = res.data.regime_evals" in js_source
    assert "res.data.measurements_source || null" in js_source
    assert "'Status: hardware priors'" in js_source

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    state = _WorkbenchServerState(profile, chip_spec)
    wb_html = advisor.render_workbench_html(
        profile, chip_spec, state.sweep, mode="live"
    )
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))

    cal_payload = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "file": "live_cal.xplane.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
        },
        "launch_gap_us": {"p50": 12.5, "p90": 15.0, "n": 10},
    }
    cal_status, cal_resp = _dispatch_post_route(
        state,
        "/api/calibrate",
        {
            "filename": "live_cal.json",
            "content_base64": base64.b64encode(
                json.dumps(cal_payload).encode("utf-8")
            ).decode("ascii"),
        },
    )
    assert cal_status == HTTP_STATUS_OK
    assert cal_resp["active"] is True
    meas_source = cal_resp.get("measurements_source")
    assert type(meas_source) is str
    assert meas_source
    regimes_list = _expect_list(cal_resp.get("regimes"))
    regime_evals = _expect_list(cal_resp.get("regime_evals"))
    assert len(regimes_list) == len(_expect_list(seed["regimes"]))
    assert len(regime_evals) == len(_expect_list(seed["regime_evals"]))

    reg1_report = _expect_dict(_expect_dict(regime_evals[1])["report"])
    reg1_lg = _expect_dict(_expect_dict(reg1_report["metrics"])["launch_gap_us"])
    assert reg1_lg["tag"] == "MEASURED"
    assert reg1_lg["value"] == pytest.approx(12.5)
    reg1_scopes = reg1_report["scopes"]
    assert isinstance(reg1_scopes, (list, tuple))
    reg1_rec = next(
        _expect_dict(sc)
        for sc in reg1_scopes
        if _expect_dict(sc)["scope"] == str(reg1_report["recommended_scope"])
    )
    reg0_workload = dict(_expect_dict(_expect_dict(regimes_list[0])["workload"]))
    adv_status, adv_resp = _dispatch_post_route(state, "/api/advise", reg0_workload)
    assert adv_status == HTTP_STATUS_OK
    pm_status, pm_resp = _dispatch_post_route(state, "/api/phase_map", reg0_workload)
    assert pm_status == HTTP_STATUS_OK

    prior_resp, prior_adv_resp, prior_pm_resp = _dispatch_prior_calibration_routes(
        profile, chip_spec, reg0_workload
    )

    js_bin = _require_js_runtime()
    _run_pin_regime_upload_gjs(
        js_bin,
        tmp_path,
        seed,
        {
            "/api/calibrate": cal_resp,
            "/api/calibrate_prior": prior_resp,
            "/api/advise": adv_resp,
            "/api/advise_prior": prior_adv_resp,
            "/api/phase_map": pm_resp,
            "/api/phase_map_prior": prior_pm_resp,
        },
        (
            meas_source,
            float(cast("float", reg1_rec["launch_us"])),
            float(cast("float", reg1_rec["step_bound_us"])),
        ),
    )


def test_workbench_fmt_ctx_512_and_pp_floor_label_and_export_pp_guard(
    tmp_path: Path,
) -> None:
    """Verify fmtCtx(512), PP>1 (1-stage) floor label, and export --pp guard."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep)
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))

    pp_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
                chip_spec,
            )
        )
    )
    pp_kpis, _, _ = _initial_shell_fields(pp_eval["report"])
    assert "(1-stage)" in pp_kpis["floor"]

    js_source = advisor.assets.load_workbench_js()
    assert "c >= 1024" in js_source
    assert "(1-stage)" in js_source

    blocked_html = tmp_path / "wb.html"
    with pytest.raises(errors.MegakernelConfigError, match=r"--export-html.*--pp"):
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--export-html",
                str(blocked_html),
                "--pp",
                "8",
            ]
        )
    assert not blocked_html.exists()

    seed["regimes"][0]["effective_context"] = 512
    seed["regimes"][0]["workload"]["context"] = 512
    seed["regime_evals"][0] = pp_eval
    seed["default_eval"] = pp_eval

    js_bin = _require_js_runtime()
    driver_js = tmp_path / "gjs_fmt_pp.js"
    driver_js.write_text(
        "\n".join(
            [
                f"const SEED_TEXT = {json.dumps(json.dumps(seed))};",
                "const nodes = new Map();",
                "function mkNode(id) {",
                "  const n = {",
                "    id, textContent: '', innerHTML: '', value: '', max: '1024',",
                "    type: 'text', style: {}, dataset: {},",
                "    classList: { toggle: function () {} },",
                "  };",
                "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
                "  nodes.set(id, n);",
                "  return n;",
                "}",
                "var window = {};",
                "var document = {",
                "  getElementById: (id) => nodes.get(id) || mkNode(id),",
                "  querySelectorAll: () => [],",
                "  documentElement: { toggleAttribute: () => {} },",
                "};",
                "var setTimeout = (fn) => { fn(); return 1; };",
                "var clearTimeout = () => {};",
                "var navigator = {};",
                "var btoa = (s) => s;",
                js_source,
                "print(JSON.stringify({",
                "  lblCtx: document.getElementById('lbl-context').textContent,",
                "  kpiFloor: document.getElementById('wb-kpi-floor').textContent,",
                "}));",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    assert rendered["lblCtx"] == "512"
    assert "(1-stage)" in rendered["kpiFloor"]


def test_workbench_stage_floor_uses_typed_step_floor_kind(tmp_path: Path) -> None:
    """Verify workbench HTML and JS branch on step_floor_kind, not source text."""
    js_source = advisor.assets.load_workbench_js()
    assert "rep.step_floor_kind === 'pipeline'" in js_source
    assert ".includes('stage')" not in js_source

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep)
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))

    pp_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
                chip_spec,
            )
        )
    )
    assert pp_eval["report"]["step_floor_kind"] == "pipeline"
    pp_eval["report"]["metrics"]["step_floor_us"]["source"] = (
        "reworded pipeline floor without legacy token"
    )
    pp_kpis, _, _ = _initial_shell_fields(pp_eval["report"])
    assert "(1-stage)" in pp_kpis["floor"]

    seed["regime_evals"][0] = pp_eval
    seed["default_eval"] = pp_eval
    js_bin = _require_js_runtime()
    driver_js = tmp_path / "gjs_step_floor_kind.js"
    driver_js.write_text(
        "\n".join(
            [
                f"const SEED_TEXT = {json.dumps(json.dumps(seed))};",
                "const nodes = new Map();",
                "function mkNode(id) {",
                "  const n = {",
                "    id, textContent: '', innerHTML: '', value: '', max: '1024',",
                "    type: 'text', style: {}, dataset: {},",
                "    classList: { toggle: function () {} },",
                "  };",
                "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
                "  nodes.set(id, n);",
                "  return n;",
                "}",
                "var window = {};",
                "var document = {",
                "  getElementById: (id) => nodes.get(id) || mkNode(id),",
                "  querySelectorAll: () => [],",
                "  documentElement: { toggleAttribute: () => {} },",
                "};",
                "var setTimeout = (fn) => { fn(); return 1; };",
                "var clearTimeout = () => {};",
                "var navigator = {};",
                "var btoa = (s) => s;",
                js_source,
                "print(JSON.stringify({",
                "  kpiFloor: document.getElementById('wb-kpi-floor').textContent,",
                "}));",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    assert "(1-stage)" in rendered["kpiFloor"]


def _extract_html_control_specs(wb_html: str) -> dict[str, dict[str, object]]:
    """Extract `<select>` options and `<input>` range bounds from workbench HTML."""
    specs_by_id: dict[str, dict[str, object]] = {}
    for match in re.finditer(
        r'<select\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</select>',
        wb_html,
        re.DOTALL,
    ):
        control_id, inner = match.groups()
        options = re.findall(r'<option\b[^>]*\bvalue="([^"]*)"', inner)
        specs_by_id[control_id] = {
            "tagName": "SELECT",
            "type": "select-one",
            "options": options,
            "value": options[0] if options else "",
        }
    for match in re.finditer(r"<input\b([^>]*)/?>", wb_html):
        attrs = match.group(1)
        id_match = re.search(r'\bid="([^"]+)"', attrs)
        if id_match is None:
            continue
        control_id = id_match.group(1)
        type_match = re.search(r'\btype="([^"]+)"', attrs)
        min_match = re.search(r'\bmin="([^"]+)"', attrs)
        max_match = re.search(r'\bmax="([^"]+)"', attrs)
        val_match = re.search(r'\bvalue="([^"]*)"', attrs)
        specs_by_id[control_id] = {
            "tagName": "INPUT",
            "type": type_match.group(1) if type_match else "text",
            "min": min_match.group(1) if min_match else "",
            "max": max_match.group(1) if max_match else "",
            "value": val_match.group(1) if val_match else "",
            "checked": bool(re.search(r"\bchecked\b", attrs)),
        }
    return specs_by_id


def _browser_dom_preamble(
    seed: dict[str, object],
    wb_html: str,
    *,
    mock_fetch_js: str | None = None,
) -> list[str]:
    """Build a `gjs` DOM preamble enforcing select and range-input rules."""
    seed_json = json.dumps(seed)
    control_specs_json = json.dumps(_extract_html_control_specs(wb_html))
    lines = [
        f"const SEED_TEXT = {json.dumps(seed_json)};",
        f"const CONTROL_SPECS = {control_specs_json};",
        "const nodes = new Map();",
        "function mkNode(id) {",
        "  const spec = CONTROL_SPECS[id];",
        "  if (spec && spec.tagName === 'SELECT') {",
        "    const opts = (spec.options || []).map((v) => ({",
        "      tagName: 'OPTION', value: String(v), textContent: String(v),",
        "    }));",
        "    let curVal = opts.length ? opts[0].value : '';",
        "    const sel = {",
        "      id, tagName: 'SELECT', type: 'select-one', textContent: '',",
        "      innerHTML: '', style: {}, dataset: {}, options: opts,",
        "      classList: { toggle: function () {} },",
        "      appendChild: (opt) => { opts.push(opt); return opt; },",
        "      add: (opt) => { opts.push(opt); },",
        "      get value() { return curVal; },",
        "      set value(v) {",
        "        const sv = String(v);",
        "        curVal = opts.some((o) => String(o.value) === sv) ? sv : '';",
        "      },",
        "    };",
        "    nodes.set(id, sel);",
        "    return sel;",
        "  }",
        "  if (spec && spec.tagName === 'INPUT' && spec.type === 'range') {",
        "    let curMin = String(spec.min || '0');",
        "    let curMax = String(spec.max || '100');",
        "    let curVal = String(spec.value || curMin);",
        "    const clamp = (raw) => {",
        "      let num = Number(raw);",
        "      if (!Number.isFinite(num)) num = Number(curMin);",
        "      num = Math.max(Number(curMin), Math.min(Number(curMax), num));",
        "      return String(num);",
        "    };",
        "    const rng = {",
        "      id, tagName: 'INPUT', type: 'range', textContent: '', innerHTML: '',",
        "      style: {}, dataset: {}, classList: { toggle: function () {} },",
        "      get min() { return curMin; },",
        "      set min(v) { curMin = String(v); },",
        "      get max() { return curMax; },",
        "      set max(v) { curMax = String(v); },",
        "      get value() { return curVal; },",
        "      set value(v) { curVal = clamp(v); },",
        "    };",
        "    nodes.set(id, rng);",
        "    return rng;",
        "  }",
        "  const n = {",
        "    id, tagName: (spec && spec.tagName) || 'DIV',",
        "    type: (spec && spec.type) || 'text',",
        "    textContent: '', innerHTML: '',",
        "    value: (spec && spec.value) || '',",
        "    checked: Boolean(spec && spec.checked),",
        "    min: (spec && spec.min) || '',",
        "    max: (spec && spec.max) || '1024',",
        "    style: {}, dataset: {},",
        "    classList: { toggle: function () {} },",
        "  };",
        "  if (id === 'advisor-data') n.textContent = SEED_TEXT;",
        "  nodes.set(id, n);",
        "  return n;",
        "}",
        "var window = {};",
        "var document = {",
        "  getElementById: (id) => nodes.get(id) || mkNode(id),",
        "  querySelectorAll: () => [],",
        "  createElement: (tag) => ({",
        "    tagName: String(tag).toUpperCase(), value: '', textContent: '',",
        "  }),",
        "  documentElement: { toggleAttribute: () => {} },",
        "};",
        "var setTimeout = (fn) => { fn(); return 1; };",
        "var clearTimeout = () => {};",
        "var navigator = {};",
        "var btoa = (s) => s;",
    ]
    if mock_fetch_js is not None:
        lines.append(mock_fetch_js)
    return lines


def test_workbench_rejects_unknown_keys_and_preserves_wide_axes_and_ring_plan(
    tmp_path: Path,
) -> None:
    """Verify strict mapping/HTTP allowlists and browser DOM wide-axis preservation."""
    for bad_mapping in (
        {"batch_size": 32},
        {"efficiency": {"eta_hbm": 0.8, "eta_typo": 0.9}},
        {"efficiency": {"eta_hbm": 0.8}, "eta_hbm": 0.9},
        {"ring_plan": {"dense_slots": 2, "unknown_slot": 1}},
    ):
        with pytest.raises(errors.MegakernelConfigError):
            specs.workload_spec_from_mapping(bad_mapping)

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        for route in ("/api/advise", "/api/phase_map"):
            for bad_payload in (
                {"batch": 16, "unknown_field": 1},
                {"efficiency": {"eta_hbm": 0.8}, "eta_hbm": 0.9},
                {"ring_plan": {"dense_slots": 2, "bad_ring_key": 3}},
            ):
                status, body = _post_json(host, port, route, bad_payload)
                assert status == HTTP_STATUS_BAD_REQUEST
                assert "error" in body
        cal_bytes = json.dumps(
            {
                "schema": "advisor.measurements.v1",
                "source": {"kind": "xplane", "file": "ok.xplane.pb"},
                "launch_gap_us": {"p50": 1.5, "p90": 2.0, "n": 4},
            }
        ).encode("utf-8")
        bad_cal_status, bad_cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "ok.json",
                "content_base64": base64.b64encode(cal_bytes).decode("ascii"),
                "unknown_calibrate_key": True,
            },
        )
        assert bad_cal_status == HTTP_STATUS_BAD_REQUEST
        assert "error" in bad_cal_body

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    custom_ring = advisor.RingPlan(dense_slots=2, expert_slots=2)
    wide_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=128,
        tp=16,
        dp=16,
        ep=256,
        ring_plan=custom_ring,
    )
    sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            tp=16, dp=16, ep=256, base_workload=wide_workload, deployment_preset=False
        ),
    )
    wide_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile, wide_workload, chip_spec
            )
        )
    )
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    seed["regimes"][0]["effective_context"] = 128
    seed["regimes"][0]["workload"] = {
        **seed["regimes"][0]["workload"],
        "context": 128,
        "tp": 16,
        "dp": 16,
        "ep": 256,
        "ring_plan": dataclasses.asdict(custom_ring),
    }
    seed["regime_evals"][0] = wide_eval
    seed["default_eval"] = wide_eval

    js_bin = _require_js_runtime()
    js_source = advisor.assets.load_workbench_js()
    fetch_mock = "\n".join(
        [
            "const postedPayloads = [];",
            f"const WIDE_EVAL = {json.dumps(wide_eval)};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  postedPayloads.push({ route, body });",
            "  return { ok: true, json: async () => WIDE_EVAL };",
            "};",
        ]
    )
    driver_js = tmp_path / "gjs_wide_axes_ring.js"
    driver_js.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed, wb_html, mock_fetch_js=fetch_mock),
                js_source,
                "(async () => {",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  print(JSON.stringify({",
                "    epVal: document.getElementById('ctl-ep').value,",
                "    ctxVal: document.getElementById('ctl-context').value,",
                "    postedPayloads,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    rendered = json.loads(_run_workbench_js(js_bin, driver_js))
    assert rendered["epVal"] == "256"
    assert rendered["ctxVal"] == "128"
    posted = _expect_list(rendered["postedPayloads"])
    assert posted
    posted_body = _expect_dict(_expect_dict(posted[-1])["body"])
    assert posted_body["ep"] == WIDE_EP_AXIS
    assert posted_body["context"] == CUSTOM_CONTEXT_LEN
    posted_ring = _expect_dict(posted_body["ring_plan"])
    assert posted_ring["dense_slots"] == CUSTOM_RING_SLOTS
    assert posted_ring["expert_slots"] == CUSTOM_RING_SLOTS


def test_serve_allowlists_port_validation_and_atomic_upload_sanitization() -> None:
    """Verify allowlist invariants, bool-port checks, and atomic upload errors."""
    expected_workload_keys = (
        frozenset(f.name for f in dataclasses.fields(advisor.WorkloadSpec))
        | advisor.specs.ALLOWED_EFFICIENCY_KEYS
    )
    expected_ring_keys = frozenset(
        {
            "dense_slots",
            "expert_slots",
            "dense_slot_bytes",
            "expert_slot_bytes",
            "compiler_spill_reserve_bytes",
        }
    )
    assert expected_workload_keys == advisor.specs.ALLOWED_WORKLOAD_MAPPING_KEYS
    assert expected_ring_keys == advisor.specs.ALLOWED_RING_PLAN_KEYS

    for bad_port in (False, True, -1, MAX_TCP_PORT + 1):
        with pytest.raises(errors.MegakernelConfigError, match="--port"):
            advisor.serve.WorkbenchServerOptions(port=bad_port)
        with pytest.raises(errors.MegakernelConfigError, match="--port"):
            advisor.create_workbench_server(model="qwen3.5-397b", port=bad_port)

    valid_cal = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "file": "boot.xplane.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
        },
        "launch_gap_us": {"p50": 1.8, "p90": 2.4, "n": 12},
    }
    zero_metric_trace = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "file": "empty.xplane.pb",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
        },
    }
    prior_doc = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "architectural_prior",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
        },
    }

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        cal_status, cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "SAMPLE.JSON",
                "content_base64": base64.b64encode(
                    json.dumps(valid_cal).encode("utf-8")
                ).decode("ascii"),
                "phase": "decode",
            },
        )
        assert cal_status == HTTP_STATUS_OK
        assert isinstance(cal_body.get("audit_inner_html"), str)
        assert cal_body["audit_inner_html"]
        initial_source = cal_body["measurements_source"]
        assert isinstance(initial_source, str)
        assert initial_source

        xplane_status, xplane_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "TRACE_UPPER.XPLANE.PB",
                "content_base64": base64.b64encode(
                    _build_xplane_bytes(synthetic_default=True)
                ).decode("ascii"),
                "phase": "decode",
            },
        )
        assert xplane_status == HTTP_STATUS_OK
        active_source = xplane_body["measurements_source"]
        assert isinstance(active_source, str)
        assert active_source

        for bad_phase in ("bogus_phase", 123):
            phase_err_status, phase_err_body = _post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "prior.json",
                    "content_base64": base64.b64encode(
                        json.dumps(prior_doc).encode("utf-8")
                    ).decode("ascii"),
                    "phase": bad_phase,
                },
            )
            assert phase_err_status == HTTP_STATUS_BAD_REQUEST
            assert "error" in phase_err_body

        bad_json_status, bad_json_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "corrupt_upper.JSON",
                "content_base64": base64.b64encode(b"{corrupt").decode("ascii"),
            },
        )
        assert bad_json_status == HTTP_STATUS_BAD_REQUEST
        assert "corrupt_upper.JSON" in str(bad_json_body["error"])
        assert "mka_wb_upload_" not in str(bad_json_body["error"])

        empty_status, empty_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "empty_trace.JSON",
                "content_base64": base64.b64encode(
                    json.dumps(zero_metric_trace).encode("utf-8")
                ).decode("ascii"),
            },
        )
        assert empty_status == HTTP_STATUS_BAD_REQUEST
        assert "zero empirical metrics" in str(empty_body["error"])

        adv_status, adv_body = _post_json(
            host,
            port,
            "/api/advise",
            {"phase": "decode", "batch": 16, "context": 8192},
        )
        assert adv_status == HTTP_STATUS_OK
        adv_metrics = _expect_dict(_expect_dict(adv_body["report"])["metrics"])
        assert _expect_dict(adv_metrics["launch_gap_us"])["tag"] == "MEASURED"

        reset_status, reset_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "RESET_PRIOR.JSON",
                "content_base64": base64.b64encode(
                    json.dumps(prior_doc).encode("utf-8")
                ).decode("ascii"),
            },
        )
        assert reset_status == HTTP_STATUS_OK
        assert reset_body["measurements_source"] is None


def test_serve_inherits_mesh_defaults_and_gates_bucket_schedule() -> None:
    """Verify omitted mesh defaults on kimi-k3, base tuning, and bucket gating."""
    with _running_workbench_server(model_slug="kimi-k3") as (host, port):
        status, body = _post_json(
            host, port, "/api/advise", {"phase": "decode", "batch": 16}
        )
        assert status == HTTP_STATUS_OK
        rep = _expect_dict(body["report"])
        assert rep["hbm_fits"] is True
        assert rep["layout"] == "TP32 x EP32 x DCP32"

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_tuning = advisor.WorkloadSpec(
        phase="decode",
        tp=8,
        ep=8,
        vmem_budget_mib=10.0,
        dma_buffers=3,
        vmem_alias=False,
    )
    server = advisor.create_workbench_server(
        model=profile,
        chip=chip_spec,
        options=advisor.serve.WorkbenchServerOptions(
            host="127.0.0.1",
            port=0,
            base_workload=base_tuning,
        ),
    )
    try:
        state = cast("_WorkbenchHTTPServer", server).workbench_state
        _, active_sweep = state.snapshot()
        prefill_ref = advisor.workbench.sweep_reference_workload(
            active_sweep, phase="prefill"
        )
        assert prefill_ref.vmem_budget_mib == pytest.approx(10.0)
        assert prefill_ref.dma_buffers == CUSTOM_DMA_SLOTS
        assert prefill_ref.vmem_alias is False
        assert active_sweep.prefill_parallelism is not None
        assert prefill_ref.tp == active_sweep.prefill_parallelism.tp
        assert prefill_ref.dp == active_sweep.prefill_parallelism.dp

        adv_status, adv_resp = _dispatch_post_route(
            state, "/api/advise", {"phase": "decode", "batch": 16}
        )
        assert adv_status == HTTP_STATUS_OK
        adv_report = _expect_dict(adv_resp["report"])
        assert adv_report["vmem_budget_mib"] == pytest.approx(10.0)

        custom_pm_status, custom_pm_resp = _dispatch_post_route(
            state,
            "/api/phase_map",
            {"phase": "decode", "tp": 4, "ep": 8, "dp": 2},
        )
        assert custom_pm_status == HTTP_STATUS_OK
        assert "bucket_schedule" not in custom_pm_resp
        assert "bucket_schedule_note" in custom_pm_resp

        vmem_pm_status, vmem_pm_resp = _dispatch_post_route(
            state,
            "/api/phase_map",
            {
                "phase": "decode",
                "tp": active_sweep.parallelism.tp,
                "ep": active_sweep.parallelism.ep,
                "vmem_budget_mib": 8.0,
            },
        )
        assert vmem_pm_status == HTTP_STATUS_OK
        assert "bucket_schedule" not in vmem_pm_resp

        match_pm_status, match_pm_resp = _dispatch_post_route(
            state,
            "/api/phase_map",
            {
                "phase": "decode",
                "tp": active_sweep.parallelism.tp,
                "ep": active_sweep.parallelism.ep,
                "vmem_budget_mib": 10.0,
            },
        )
        assert match_pm_status == HTTP_STATUS_OK
        assert "bucket_schedule" in match_pm_resp

        kv_split_override = (
            active_sweep.parallelism.dcp if active_sweep.parallelism.dcp > 1 else 2
        )
        for override in (
            {"eta_dense": 0.5},
            {"moe_mode": "grouped_on_chip"},
            {"moe_mode": "masked_on_chip", "moe_mode_explicit": True},
            {"moe_mode": "grouped_in_hbm", "moe_mode_explicit": True},
            {"kv_split": kv_split_override},
            {"hbm_utilization_cap": 0.7},
            {"dispatch_regime": "zero_floor"},
            {"ring_plan": {"dense_slots": 3, "expert_slots": 2}},
        ):
            ov_status, ov_resp = _dispatch_post_route(
                state,
                "/api/phase_map",
                {
                    "phase": "decode",
                    "tp": active_sweep.parallelism.tp,
                    "ep": active_sweep.parallelism.ep,
                    **override,
                },
            )
            assert ov_status == HTTP_STATUS_OK
            assert "bucket_schedule" not in ov_resp
            assert "bucket_schedule_note" in ov_resp
    finally:
        server.server_close()


def test_serve_phase_map_preserves_bucket_schedule_for_startup_regimes() -> None:
    """Verify unmodified startup regime workloads retain `bucket_schedule`."""
    model_slug = "qwen3.5-397b"
    sweep = advisor.advise_regimes(model_slug, "tpu7x")
    expected_schedule = advisor.build_bucket_schedule(sweep).to_dict()
    decode_med = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Med")
    )

    with _running_workbench_server(model_slug=model_slug) as (host, port):
        med_status, med_payload = _post_json(
            host,
            port,
            "/api/phase_map",
            dict(decode_med.workload),
        )
        assert med_status == HTTP_STATUS_OK
        assert med_payload["bucket_schedule"] == expected_schedule
        assert "bucket_schedule_note" not in med_payload

        for entry in sweep.regimes:
            reg_status, reg_payload = _post_json(
                host,
                port,
                "/api/phase_map",
                dict(entry.workload),
            )
            assert reg_status == HTTP_STATUS_OK
            assert reg_payload["bucket_schedule"] == expected_schedule, entry.label
            assert "bucket_schedule_note" not in reg_payload, entry.label

        decode_med_flat = {
            key: val for key, val in decode_med.workload.items() if key != "efficiency"
        }
        for override in (
            {"eta_dense": 0.5},
            {"moe_mode": "masked_on_chip", "moe_mode_explicit": True},
            {"kv_split": 4},
            {"hbm_utilization_cap": 0.7},
            {"dispatch_regime": "zero_floor"},
            {"ring_plan": {"dense_slots": 3, "expert_slots": 2}},
        ):
            ov_status, ov_payload = _post_json(
                host,
                port,
                "/api/phase_map",
                {**decode_med_flat, **override},
            )
            assert ov_status == HTTP_STATUS_OK
            assert "bucket_schedule" not in ov_payload
            assert "bucket_schedule_note" in ov_payload


def test_phase_map_scales_prefill_pcp_and_mixed_isl_and_embeds_defaults() -> None:
    """Verify prefill PCP chunking, mixed ISL clamping, and embedded UI metadata."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)

    prefill_pcp2 = advisor.WorkloadSpec(phase="prefill", tp=4, ep=8, dp=2, pcp=2)
    prefill_pm = advisor.workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=advisor.workbench.PhaseMapOptions(
            phase="prefill", base_workload=prefill_pcp2
        ),
    )
    for raw_cell in _expect_list(prefill_pm["cells"]):
        cell = _expect_dict(raw_cell)
        toks = cast("int", cell["tokens"])
        assert cell["chunk_size"] == toks * 2
        assert cell["active_tokens"] == toks

    mixed_pcp16 = advisor.WorkloadSpec(phase="mixed", tp=4, ep=8, dp=2, pcp=16)
    mixed_pm = advisor.workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=advisor.workbench.PhaseMapOptions(
            phase="mixed", base_workload=mixed_pcp16
        ),
    )
    for raw_cell in _expect_list(mixed_pm["cells"]):
        cell = _expect_dict(raw_cell)
        toks = cast("int", cell["tokens"])
        assert cast("int", cell["isl"]) >= cast("int", cell["chunk_size"])
        assert not str(cell["verdict"]).startswith("invalid_config(")
        assert cell["active_tokens"] == toks

    seed = advisor.workbench.build_workbench_seed(profile, chip_spec, sweep)
    assert seed["workload_fields"] == sorted(
        advisor.specs.ALLOWED_WORKLOAD_MAPPING_KEYS
    )
    assert seed["phase_defaults"] == advisor.workbench.WORKBENCH_PHASE_DEFAULTS


def test_serve_cli_browser_pp_hf_repo_export_and_path_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify serve CLI --no-browser, browser launch, --pp, --hf-repo, and paths."""
    captured_options: list[tuple[str, advisor.serve.WorkbenchServerOptions]] = []

    def _fake_run_workbench_server(
        *,
        model: str | advisor.ModelProfile,
        chip: str | advisor.ChipSpec = advisor.constants.DEFAULT_CHIP,
        options: advisor.serve.WorkbenchServerOptions | None = None,
    ) -> int:
        """Record invoked model name and server options without binding sockets."""
        assert options is not None
        _ = chip
        model_name = model.name if isinstance(model, advisor.ModelProfile) else model
        captured_options.append((model_name, options))
        return 0

    monkeypatch.setattr(
        advisor.serve, "run_workbench_server", _fake_run_workbench_server
    )
    monkeypatch.setattr(advisor.cli, "run_workbench_server", _fake_run_workbench_server)

    assert advisor.main(["serve", "--model", "qwen3.5-397b", "--no-browser"]) == 0
    assert captured_options[-1][0] == "qwen3.5-397b"
    assert captured_options[-1][1].open_browser is False
    assert captured_options[-1][1].pp == 1

    assert (
        advisor.main(
            [
                "serve",
                "--hf-repo",
                "Qwen/Qwen3.5-397B-A17B-FP8",
                "--pp",
                "2",
                "--port",
                "0",
            ]
        )
        == 0
    )
    assert captured_options[-1][0] == "qwen3.5-397b"
    assert captured_options[-1][1].open_browser is True
    assert captured_options[-1][1].pp == LIVE_PP_STAGE_COUNT

    monkeypatch.undo()
    opened_urls: list[str] = []

    class _FakeServer:
        """Minimal stub HTTP server recording lifecycle calls."""

        server_address = ("127.0.0.1", 54321)

        def __init__(self) -> None:
            """Initialize empty ready callback slot."""
            self._on_ready: Callable[[], object] | None = None

        def set_on_ready(self, callback: Callable[[], object] | None) -> None:
            """Store one-shot callback for invocation inside `serve_forever`."""
            self._on_ready = callback

        def serve_forever(self) -> None:
            """Invoke any registered ready callback and return immediately."""
            if self._on_ready is not None:
                cb = self._on_ready
                self._on_ready = None
                cb()

        def server_close(self) -> None:
            """Return immediately for unit test."""

    monkeypatch.setattr(
        advisor.serve, "create_workbench_server", lambda **_kwargs: _FakeServer()
    )
    monkeypatch.setattr(
        advisor.serve.webbrowser,
        "open",
        lambda url: opened_urls.append(url) or True,
    )
    assert (
        advisor.serve.run_workbench_server(
            model="qwen3.5-397b",
            options=advisor.serve.WorkbenchServerOptions(open_browser=True, port=0),
        )
        == 0
    )
    assert opened_urls == ["http://127.0.0.1:54321/"]

    monkeypatch.undo()
    colliding_html = tmp_path / "same_output.html"
    with pytest.raises(
        errors.MegakernelConfigError,
        match=r"--html.*--workbench-html",
    ):
        advisor.main(
            [
                "--model",
                "qwen3.5-397b",
                "--regime-sweep",
                "--html",
                str(colliding_html),
                "--workbench-html",
                str(colliding_html),
            ]
        )

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_sweep = advisor.advise_regimes(profile, chip_spec)
    invalid_sweep = dataclasses.replace(
        base_sweep,
        regimes=(
            dataclasses.replace(
                base_sweep.regimes[0], verdict="invalid_config(synthetic)"
            ),
            *base_sweep.regimes[1:],
        ),
    )
    monkeypatch.setattr(
        advisor.cli, "advise_regimes", lambda *_args, **_kwargs: invalid_sweep
    )
    invalid_export = tmp_path / "invalid_export.html"
    assert (
        advisor.main(
            [
                "serve",
                "--model",
                "qwen3.5-397b",
                "--export-html",
                str(invalid_export),
            ]
        )
        == advisor.constants.INVALID_CONFIG_EXIT_CODE
    )
    assert invalid_export.is_file()


def _build_ui_guard_seeds(
    profile: advisor.ModelProfile,
    chip_spec: advisor.ChipSpec,
    seed: dict[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    """Construct custom and empty-regime workbench seeds for UI guard checks."""
    decode_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
                chip_spec,
            )
        )
    )
    microbatch_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(
                    phase="prefill", batch=1, isl=4096, microbatches=4, tp=8, ep=8
                ),
                chip_spec,
            )
        )
    )
    cal_e2e_meas = advisor.specs.MeasurementsData(
        source_desc="trace:e2e.xplane.pb",
        source_chip="tpu7x",
        source_model="qwen3.5-397b",
        source_phase="decode",
        source_batch=16,
        source_tp=8,
        source_pp=1,
        launch_gap_p50_us=2.0,
        launch_gap_p90_us=2.5,
        launch_gap_n=10,
        step_time_us=1200.0,
        per_op_step_us=1400.0,
        step_coverage=0.85,
    )
    cal_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8),
                chip_spec,
                measurements=cal_e2e_meas,
            )
        )
    )
    unmeasured_prefill_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile,
                advisor.WorkloadSpec(phase="prefill", batch=2, dp=2, tp=4, ep=8),
                chip_spec,
                measurements=advisor.specs.MeasurementsData(
                    source_desc="trace:decode_only.xplane.pb",
                    source_chip="tpu7x",
                    source_model="qwen3.5-397b",
                    source_phase="decode",
                    source_batch=16,
                    source_tp=8,
                    step_time_us=1200.0,
                    per_op_step_us=1400.0,
                    step_coverage=0.85,
                ),
            )
        )
    )
    overflow_eval = json.loads(json.dumps(decode_eval))
    for sc in overflow_eval["report"]["scopes"]:
        if sc["scope"] == overflow_eval["report"]["recommended_scope"]:
            sc["feasible"] = False
            sc["max_vmem_tokens"] = 0

    seed_custom = json.loads(json.dumps(seed))
    seed_custom["measurements_source"] = "trace:decode_only.xplane.pb"
    seed_custom["default_eval"] = unmeasured_prefill_eval
    seed_custom["regime_evals"][0] = decode_eval
    seed_custom["regime_evals"][1] = microbatch_eval
    seed_custom["regime_evals"][2] = cal_eval
    seed_custom["phase_map"]["cells"][0]["verdict"] = "invalid_config(bad_mesh)"
    seed_custom["phase_map"]["cells"][0]["hbm_fits"] = False
    seed_custom["phase_map"]["cells"][1]["verdict"] = "separate_likely"
    seed_custom["phase_map"]["cells"][1]["hbm_fits"] = False

    empty_seed = json.loads(json.dumps(seed))
    empty_seed["regimes"] = []
    empty_seed["regime_evals"] = []
    empty_seed["default_eval"] = overflow_eval
    return seed_custom, empty_seed, decode_eval, cal_eval


def _append_waterfall_mismatch_regimes(
    seed_custom: dict[str, object],
    profile: advisor.ModelProfile,
    chip_spec: advisor.ChipSpec,
) -> tuple[int, int, int, int]:
    """Append `pp` and `microbatches` regimes for cross-unit waterfall guard checks."""
    guard_cases = [
        ("pp4", advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=4)),
        ("pp8", advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8)),
        (
            "mb4",
            advisor.WorkloadSpec(
                phase="prefill",
                batch=4,
                isl=256,
                chunk_size=0,
                microbatches=4,
                tp=8,
                ep=8,
            ),
        ),
        (
            "mb8",
            advisor.WorkloadSpec(
                phase="prefill",
                batch=8,
                isl=256,
                chunk_size=0,
                microbatches=8,
                tp=8,
                ep=8,
            ),
        ),
    ]
    regimes = cast("list[dict[str, object]]", seed_custom["regimes"])
    regime_evals = cast("list[dict[str, object]]", seed_custom["regime_evals"])
    base_idx = len(regimes)
    for label, wl in guard_cases:
        ev = json.loads(
            json.dumps(
                advisor.workbench.evaluate_workbench_payload(profile, wl, chip_spec)
            )
        )
        regime_evals.append(ev)
        regimes.append(
            {
                **ev["report"],
                "label": label,
                "workload": json.loads(json.dumps(dataclasses.asdict(wl))),
            }
        )
    return base_idx, base_idx + 1, base_idx + 2, base_idx + 3


def _assert_empty_regimes_overflow_gjs(
    js_bin: str,
    tmp_path: Path,
    empty_seed: dict[str, object],
    wb_html: str,
) -> None:
    """Verify VMEM arena renders `[OVERFLOW]` when regimes are empty."""
    js_source = advisor.assets.load_workbench_js()
    empty_driver = tmp_path / "gjs_empty_regimes_overflow.js"
    empty_driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(empty_seed, wb_html),
                js_source,
                (
                    "print(JSON.stringify({ arenaSvg: "
                    "document.getElementById('wb-vmem-arena-svg').innerHTML }));"
                ),
            ]
        ),
        encoding="utf-8",
    )
    empty_res = json.loads(_run_workbench_js(js_bin, empty_driver))
    assert "#EF4444" in empty_res["arenaSvg"]
    assert "[OVERFLOW]" in empty_res["arenaSvg"]
    assert 'fill="#10B981" font-size="12"' not in empty_res["arenaSvg"]


def test_workbench_js_phase_switch_status_render_and_state_guards(
    tmp_path: Path,
) -> None:
    """Verify phase switching, status colors, cross-unit guard, and state handling."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = json.loads(match.group(1).replace("<\\/", "</"))
    seed_custom, empty_seed, decode_eval, cal_eval = _build_ui_guard_seeds(
        profile, chip_spec, seed
    )

    js_bin = _require_js_runtime()
    pp4_idx, pp8_idx, mb4_idx, mb8_idx = _append_waterfall_mismatch_regimes(
        seed_custom, profile, chip_spec
    )
    js_source = advisor.assets.load_workbench_js()
    fetch_mock = "\n".join(
        [
            "const postedCalls = [];",
            f"const DECODE_EVAL = {json.dumps(decode_eval)};",
            f"const CAL_EVAL = {json.dumps(cal_eval)};",
            "let failUpload = false;",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  postedCalls.push({ route, body });",
            "  if (route === '/api/calibrate' && failUpload) {",
            "    throw new Error('network down');",
            "  }",
            "  if (route === '/api/calibrate') {",
            "    return {",
            "      ok: true,",
            "      json: async () => ({",
            "        measurements_source: 'trace:uploaded.xplane.pb',",
            "        regimes: [],",
            "        regime_evals: [],",
            (
                "        audit_inner_html: "
                "'<section id=\"updated-audit\">Refreshed Audit</section>',"
            ),
            "      }),",
            "    };",
            "  }",
            "  if (route === '/api/phase_map') {",
            "    return {",
            "      ok: true,",
            "      json: async () => ({",
            "        token_grid: [1], context_grid: [1024], cells: [],",
            "        bucket_schedule_note: 'Omitted custom',",
            "      }),",
            "    };",
            "  }",
            "  return { ok: true, json: async () => DECODE_EVAL };",
            "};",
        ]
    )
    driver_js = tmp_path / "gjs_full_ui_guards.js"
    driver_js.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed_custom, wb_html, mock_fetch_js=fetch_mock),
                js_source,
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const unmeasuredDrawer = byId('wb-deriv-drawer').innerHTML;",
                "  window.wbPinRegime(2, 'A');",
                "  const calTopSummary = byId('wb-verdict-summary').innerHTML;",
                "  window.wbPinRegime(1, 'A');",
                "  const mbFloor = byId('wb-kpi-floor').textContent;",
                "  window.wbPinRegime(0, 'B');",
                ("  const mismatchSummary = byId('wb-waterfall-summary').textContent;"),
                f"  window.wbPinRegime({pp4_idx}, 'A');",
                f"  window.wbPinRegime({pp8_idx}, 'B');",
                "  const ppMismatchSummary = byId('wb-waterfall-summary').textContent;",
                "  const ppMismatchTitle = byId('wb-waterfall-title').textContent;",
                f"  window.wbPinRegime({mb4_idx}, 'A');",
                f"  window.wbPinRegime({mb8_idx}, 'B');",
                "  const mbMismatchSummary = byId('wb-waterfall-summary').textContent;",
                "  const mbMismatchTitle = byId('wb-waterfall-title').textContent;",
                "  window.wbClearB();",
                "  window.wbSelectScope('per_op');",
                "  window.wbPinRegime(0, 'A');",
                "  const resetInspect = byId('wb-deriv-drawer').innerHTML;",
                "  byId('ctl-batch').value = '64';",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  window.wbPinRegime(2, 'B');",
                "  window.wbSwapAB();",
                "  window.wbSwapAB();",
                "  const batchAfterDoubleSwap = byId('ctl-batch').value;",
                "  byId('ctl-phase').value = 'verify';",
                "  window.wbOnPhaseChange();",
                "  await Promise.resolve();",
                "  const verifySeqMin = byId('ctl-seq-tokens').min;",
                "  const verifySeqVal = byId('ctl-seq-tokens').value;",
                "  byId('ctl-phase').value = 'prefill';",
                "  window.wbOnPhaseChange();",
                "  await Promise.resolve();",
                "  const prefillBatch = byId('ctl-batch').value;",
                "  byId('ctl-out-tps').value = '500';",
                "  byId('ctl-mean-tpot').value = '20';",
                "  window.wbApplyLittlesLaw();",
                "  const batchAfterLittlesPrefill = byId('ctl-batch').value;",
                "  const prefillBanner = byId('wb-invalid-banner').textContent;",
                "  byId('ctl-phase').value = 'mixed';",
                "  window.wbOnPhaseChange();",
                "  await Promise.resolve();",
                "  const phaseMapSvg = byId('wb-phase-map-svg').innerHTML;",
                "  const mkBytes = async () => new Uint8Array([123, 125]).buffer;",
                (
                    "  await window.wbUploadCalibrationFile("
                    "{ name: 'ok.json', arrayBuffer: mkBytes });"
                ),
                "  const auditHtml = byId('view-audit').innerHTML;",
                "  const schedPre = byId('wb-bucket-schedule-pre').textContent;",
                "  failUpload = true;",
                (
                    "  await window.wbUploadCalibrationFile("
                    "{ name: 'neterr.json', arrayBuffer: mkBytes });"
                ),
                "  const calErrStatus = byId('wb-cal-status').textContent;",
                "  print(JSON.stringify({",
                "    unmeasuredDrawer, mbFloor, calTopSummary, mismatchSummary,",
                "    ppMismatchSummary, ppMismatchTitle,",
                "    mbMismatchSummary, mbMismatchTitle,",
                "    resetInspect, batchAfterDoubleSwap, verifySeqMin,",
                "    verifySeqVal, prefillBatch, batchAfterLittlesPrefill,",
                "    prefillBanner, phaseMapSvg, auditHtml, schedPre,",
                "    calErrStatus, postedCalls,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    res = json.loads(_run_workbench_js(js_bin, driver_js))
    assert "ASSUMED" in res["unmeasuredDrawer"]
    assert "MEASURED" not in res["unmeasuredDrawer"]
    assert "(1-microbatch)" in res["mbFloor"]
    assert "Whole-server E2E:" in res["calTopSummary"]
    assert res["mismatchSummary"] == "Cross-unit subtraction blocked"
    assert res["ppMismatchSummary"] == "Cross-unit subtraction blocked"
    assert "pp=4" in res["ppMismatchTitle"]
    assert "pp=8" in res["ppMismatchTitle"]
    assert res["mbMismatchSummary"] == "Cross-unit subtraction blocked"
    assert "mb=4" in res["mbMismatchTitle"]
    assert "mb=8" in res["mbMismatchTitle"]
    assert "Inspecting</span><strong>" in res["resetInspect"]
    assert "per_op" not in res["resetInspect"].split("Binding", 1)[0]
    assert res["batchAfterDoubleSwap"] == "64"
    assert res["verifySeqMin"] == "2"
    assert res["verifySeqVal"] == "4"
    assert res["prefillBatch"] == "1"
    assert res["batchAfterLittlesPrefill"] == "1"
    assert "not prefill" in res["prefillBanner"]
    assert ">INV<" in res["phaseMapSvg"]
    assert "#DC2626" in res["phaseMapSvg"]
    assert ">OOM<" in res["phaseMapSvg"]
    assert "Refreshed Audit" in res["auditHtml"]
    assert res["schedPre"] == "Omitted custom"
    assert res["calErrStatus"].startswith("Error:")
    advise_bodies = [
        _expect_dict(_expect_dict(call)["body"])
        for call in _expect_list(res["postedCalls"])
        if _expect_dict(call)["route"] == "/api/advise"
    ]
    verify_post = next(b for b in advise_bodies if b["phase"] == "verify")
    assert cast("int", verify_post["spec_tokens"]) >= 1
    mixed_post = next(b for b in advise_bodies if b["phase"] == "mixed")
    assert cast("int", mixed_post["isl"]) >= cast("int", mixed_post["chunk_size"])
    _assert_empty_regimes_overflow_gjs(js_bin, tmp_path, empty_seed, wb_html)


def _send_raw_http_bytes(
    host: str,
    port: int,
    raw_request: bytes,
    *,
    shutdown_write: bool = False,
) -> tuple[int, dict[str, object]]:
    """Send raw HTTP/1.1 bytes over TCP and parse `(status_code, json_body)`."""
    chunks: list[bytes] = []
    with socket.create_connection((host, port), timeout=15.0) as sock:
        sock.sendall(raw_request)
        if shutdown_write:
            sock.shutdown(socket.SHUT_WR)
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw_resp = b"".join(chunks)
    head, _, body = raw_resp.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    status_code = int(status_line.split()[1])
    return status_code, json.loads(body.decode("utf-8"))


def _assert_calibrate_atomicity_and_prior_handling(
    host: str,
    port: int,
    state: _WorkbenchServerState,
) -> None:
    """Verify atomic `/api/calibrate` NaN rollback and prior-reset `active: False`."""
    emp_bytes = json.dumps(
        {
            "schema": "advisor.measurements.v1",
            "source": {
                "kind": "xplane",
                "file": "ok_emp.xplane.pb",
                "chip": "tpu7x",
                "model": "qwen3.5-397b",
            },
            "launch_gap_us": {"p50": 2.5, "p90": 3.0, "n": 10},
        }
    ).encode("utf-8")
    cal_status, cal_body = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "ok_emp.json",
            "content_base64": base64.b64encode(emp_bytes).decode("ascii"),
        },
    )
    assert cal_status == HTTP_STATUS_OK
    assert cal_body["active"] is True
    assert isinstance(cal_body["measurements_source"], str)
    assert cal_body["measurements_source"]

    before_meas, before_sweep = state.snapshot()
    assert before_meas is not None

    nan_prior_bytes = (
        b'{"schema":"advisor.measurements.v1",'
        b'"source":{"kind":"architectural_prior","chip":"tpu7x",'
        b'"model":"qwen3.5-397b","desc":NaN}}'
    )
    nan_prior_status, _ = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "nan_prior.json",
            "content_base64": base64.b64encode(nan_prior_bytes).decode("ascii"),
        },
    )
    assert nan_prior_status == HTTP_STATUS_BAD_REQUEST
    after_prior_meas, after_prior_sweep = state.snapshot()
    assert after_prior_meas == before_meas
    assert after_prior_sweep == before_sweep

    outer_nan_body = b'{"filename":"ok.json","content_base64":"e30=","pp":NaN}'
    outer_nan_req = (
        f"POST /api/calibrate HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(outer_nan_body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + outer_nan_body
    outer_status, _ = _send_raw_http_bytes(host, port, outer_nan_req)
    assert outer_status == HTTP_STATUS_BAD_REQUEST
    assert state.snapshot()[0] == before_meas

    prior_bytes = json.dumps(
        {
            "schema": "advisor.measurements.v1",
            "source": {
                "kind": "architectural_prior",
                "chip": "tpu7x",
                "model": "qwen3.5-397b",
            },
        }
    ).encode("utf-8")
    prior_status, prior_body = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "reset_prior.json",
            "content_base64": base64.b64encode(prior_bytes).decode("ascii"),
        },
    )
    assert prior_status == HTTP_STATUS_OK
    assert prior_body["active"] is False
    assert prior_body["measurements_source"] is None
    assert state.snapshot()[0] is None

    re_status, re_body = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "ok_emp_2.json",
            "content_base64": base64.b64encode(emp_bytes).decode("ascii"),
        },
    )
    assert re_status == HTTP_STATUS_OK
    assert re_body["active"] is True

    bundled_prior_path = (
        Path(advisor.__file__).resolve().parent
        / "data"
        / "calibration"
        / "tpu7x_public.json"
    )
    bundled_bytes = bundled_prior_path.read_bytes()
    pub_status, pub_body = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "tpu7x_public.json",
            "content_base64": base64.b64encode(bundled_bytes).decode("ascii"),
        },
    )
    assert pub_status == HTTP_STATUS_OK
    assert pub_body["active"] is False
    assert pub_body["measurements_source"] is None
    assert state.snapshot()[0] is None

    nan_emp_bytes = (
        b'{"schema":"advisor.measurements.v1",'
        b'"source":{"kind":"xplane","file":"bad.xplane.pb","chip":"tpu7x",'
        b'"model":"qwen3.5-397b","desc":NaN},'
        b'"launch_gap_us":{"p50":1.5,"p90":2.0,"n":4}}'
    )
    nan_emp_status, _ = _post_json(
        host,
        port,
        "/api/calibrate",
        {
            "filename": "nan_emp.json",
            "content_base64": base64.b64encode(nan_emp_bytes).decode("ascii"),
        },
    )
    assert nan_emp_status == HTTP_STATUS_BAD_REQUEST
    assert state.snapshot()[0] is None
    adv_status, adv_body = _post_json(
        host, port, "/api/advise", {"phase": "decode", "batch": 16}
    )
    assert adv_status == HTTP_STATUS_OK
    adv_lg = _expect_dict(_expect_dict(adv_body["report"])["metrics"])["launch_gap_us"]
    assert _expect_dict(adv_lg)["tag"] != "MEASURED"

    with pytest.raises(ValueError, match="nan"):
        state.commit_calibration(
            before_meas,
            {"schema": "advisor.measurements.v1", "bad": float("nan")},
        )
    assert state.snapshot()[0] is None


def _assert_http_header_smuggling_guards(host: str, port: int) -> None:
    """Verify `_read_json_body` rejects smuggled Content-Length and TE headers."""
    bad_requests = (
        (
            (
                f"POST /api/advise HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 2\r\n"
                "Content-Length: 999\r\n"
                "Connection: close\r\n\r\n{}"
            ).encode("ascii"),
            False,
        ),
        (
            (
                f"POST /api/advise HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 2, 2\r\n"
                "Connection: close\r\n\r\n{}"
            ).encode("ascii"),
            False,
        ),
        (
            (
                f"POST /api/advise HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n2\r\n{}\r\n0\r\n\r\n"
            ).encode("ascii"),
            False,
        ),
        (
            (
                f"POST /api/advise HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: +2\r\n"
                "Connection: close\r\n\r\n{}"
            ).encode("ascii"),
            False,
        ),
        (
            (
                f"POST /api/advise HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 100\r\n"
                "Connection: close\r\n\r\n{}"
            ).encode("ascii"),
            True,
        ),
    )
    for raw_req, do_shutdown in bad_requests:
        status, err_body = _send_raw_http_bytes(
            host, port, raw_req, shutdown_write=do_shutdown
        )
        assert status == HTTP_STATUS_BAD_REQUEST
        assert "error" in err_body


def _assert_undimensioned_trace_sweep_parity(
    profile: advisor.ModelProfile, chip_spec: advisor.ChipSpec
) -> None:
    """Assert un-dimensioned decode trace matches sidebar and eval reports."""
    undim_meas = advisor.specs.MeasurementsData(
        source_desc="trace:undim.xplane.pb",
        source_chip="tpu7x",
        source_model="qwen3.5-397b",
        source_phase="decode",
        source_batch=None,
        source_tp=None,
        launch_gap_p50_us=1.2,
        launch_gap_p90_us=1.5,
        launch_gap_n=10,
        step_time_us=10.0,
        per_op_step_us=12.0,
        step_coverage=0.9,
    )
    undim_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(measurements=undim_meas),
    )
    seed = advisor.workbench.build_workbench_seed(
        profile, chip_spec, undim_sweep, measurements=undim_meas
    )
    regimes_seq = _expect_list(seed["regimes"])
    evals_seq = _expect_list(seed["regime_evals"])
    assert len(regimes_seq) == len(evals_seq)
    for raw_reg, raw_eval in zip(regimes_seq, evals_seq, strict=True):
        reg_dict = _expect_dict(raw_reg)
        eval_report = _expect_dict(_expect_dict(raw_eval)["report"])
        assert reg_dict["recommended_scope"] == eval_report["recommended_scope"]
        assert reg_dict["confidence"] == eval_report["confidence"]


def _assert_kv_split_and_verify_spec_tokens_parity(
    profile: advisor.ModelProfile, chip_spec: advisor.ChipSpec
) -> None:
    """Assert kv_split reconciliation via with_layout and verify spec_tokens."""
    qwen_sweep = advisor.advise_regimes(profile, chip_spec)
    modified_regimes = tuple(
        dataclasses.replace(entry, workload={**entry.workload, "kv_split": 4})
        if entry.label.startswith("Decode Med")
        else entry
        for entry in qwen_sweep.regimes
    )
    kv4_sweep = dataclasses.replace(qwen_sweep, regimes=modified_regimes)
    prefill_ref = advisor.workbench.sweep_reference_workload(kv4_sweep, phase="prefill")
    assert prefill_ref.tp == 1
    assert prefill_ref.kv_split == 1
    assert advisor.advise(profile, prefill_ref, chip_spec).hbm_fits is True

    kv4_state = _WorkbenchServerState(
        profile,
        chip_spec,
        base_workload=dataclasses.replace(advisor.WorkloadSpec(), kv_split=4),
    )
    srv_status, srv_payload = _dispatch_post_route(
        kv4_state, "/api/advise", {"phase": "prefill"}
    )
    assert srv_status == HTTP_STATUS_OK
    srv_report = _expect_dict(srv_payload["report"])
    assert srv_report["hbm_fits"] is True
    assert not str(srv_report["verdict"]).startswith("invalid_config(")

    bad_kv_split = 4
    with pytest.raises(errors.MegakernelConfigError):
        _dispatch_post_route(
            kv4_state,
            "/api/advise",
            {"phase": "prefill", "tp": 1, "kv_split": bad_kv_split},
        )

    kimi_sweep = advisor.advise_regimes("kimi-k3", "tpu7x")
    kimi_verify = advisor.workbench.sweep_reference_workload(kimi_sweep, phase="verify")
    kimi_spec_tokens = 7
    assert kimi_verify.spec_tokens == kimi_spec_tokens
    custom_spec_tokens = 5
    custom_spec_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(
            layout=advisor.models.ParallelLayout(
                tp=8, ep=8, spec_tokens=custom_spec_tokens
            )
        ),
    )
    custom_verify = advisor.workbench.sweep_reference_workload(
        custom_spec_sweep, phase="verify"
    )
    assert custom_verify.spec_tokens == custom_spec_tokens
    nopreset_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(deployment_preset=False),
    )
    nopreset_verify = advisor.workbench.sweep_reference_workload(
        nopreset_sweep, phase="verify"
    )
    assert nopreset_verify.spec_tokens == advisor.constants.DEFAULT_SPEC_TOKENS


def _assert_waterfall_guard_and_phase_map_note(
    profile: advisor.ModelProfile, chip_spec: advisor.ChipSpec
) -> None:
    """Assert waterfall rejects PP unit mismatch and phase map uses scratchpad."""
    report_pp1 = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pp=1),
        chip_spec,
    )
    report_pp1_high = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=64, tp=8, ep=8, pp=1),
        chip_spec,
    )
    report_pp8 = advisor.advise(
        profile,
        advisor.WorkloadSpec(phase="decode", batch=16, tp=1, ep=1, pp=8),
        chip_spec,
    )
    with pytest.raises(errors.MegakernelConfigError):
        advisor.workbench.compute_waterfall_bars(report_pp1, report_pp8)
    same_unit_bars = advisor.workbench.compute_waterfall_bars(
        report_pp1, report_pp1_high
    )
    assert same_unit_bars.target_scope == report_pp1.recommended_scope

    pm_state = _WorkbenchServerState(profile, chip_spec)
    pm_status, pm_body = _dispatch_post_route(
        pm_state,
        "/api/phase_map",
        {"phase": "decode", "tp": 4, "ep": 8, "dp": 2},
    )
    assert pm_status == HTTP_STATUS_OK
    pm_note = str(pm_body.get("bucket_schedule_note", ""))
    assert "scratchpad" in pm_note
    assert "VMEM" not in pm_note


def test_workbench_atomic_calibration_http_headers_scoping_and_parity() -> None:
    """Verify server atomicity, HTTP parsing, scoping, and sweep parity."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    server = advisor.create_workbench_server(
        model=profile, chip=chip_spec, host="127.0.0.1", port=0
    )
    host = str(server.server_address[0])
    port = server.server_address[1]
    state = cast("_WorkbenchHTTPServer", server).workbench_state
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _assert_calibrate_atomicity_and_prior_handling(host, port, state)
        _assert_http_header_smuggling_guards(host, port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    _assert_undimensioned_trace_sweep_parity(profile, chip_spec)
    _assert_kv_split_and_verify_spec_tokens_parity(profile, chip_spec)
    _assert_waterfall_guard_and_phase_map_note(profile, chip_spec)


def _assert_qwen_vmem_headroom_and_mixed_isl_js_roundtrip(
    tmp_path: Path,
    js_bin: str,
    profile: advisor.ModelProfile,
    chip_spec: advisor.ChipSpec,
    js_source: str,
) -> tuple[dict[str, object], str]:
    """Run Qwen VMEM-headroom and mixed-ISL JS roundtrip via gjs."""
    ring_headroom_wl = advisor.WorkloadSpec(
        vmem_fit_headroom=True,
        ring_plan=advisor.RingPlan(compiler_spill_reserve_bytes=4 * 1024 * 1024),
    )
    hr_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(base_workload=ring_headroom_wl),
    )
    hr_html = advisor.render_workbench_html(profile, chip_spec, hr_sweep, mode="live")
    hr_match = ADVISOR_DATA_RE.search(hr_html)
    assert hr_match is not None
    hr_seed = _expect_dict(json.loads(hr_match.group(1).replace("<\\/", "</")))
    mixed_idx = next(
        idx
        for idx, reg in enumerate(_expect_list(hr_seed["regimes"]))
        if str(_expect_dict(reg)["label"]).startswith("Mixed Decode+Prefill")
    )
    mock_fetch_js = "\n".join(
        [
            "const postedPayloads = [];",
            f"const MOCK_EVAL = {json.dumps(hr_seed['default_eval'])};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  postedPayloads.push({ route, body });",
            "  return { ok: true, json: async () => MOCK_EVAL };",
            "};",
        ]
    )
    qwen_driver = tmp_path / "gjs_qwen_vmem_roundtrip.js"
    qwen_driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(hr_seed, hr_html, mock_fetch_js=mock_fetch_js),
                js_source,
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const lastBody = () =>",
                "    postedPayloads[postedPayloads.length - 1].body;",
                "  window.wbPinRegime(0, 'A');",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  const untouchedVmem = lastBody().vmem_budget_mib;",
                "  const untouchedLbl = byId('lbl-vmem').textContent;",
                "  byId('ctl-vmem').value = '32';",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  const editedVmem = lastBody().vmem_budget_mib;",
                "  const editedLbl = byId('lbl-vmem').textContent;",
                "  byId('ctl-vmem').value = '60';",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  const edited60IsExact = lastBody().vmem_budget_mib === 60;",
                f"  byId('ctl-vmem').value = '{hr_seed['vmem_budget_mib']}';",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  const restoredVmemIsNull = lastBody().vmem_budget_mib === null;",
                "  window.wbPinRegime(0, 'A');",
                "  byId('ctl-dp').value = '32';",
                "  byId('ctl-batch').value = '32';",
                "  byId('ctl-phase').value = 'verify';",
                "  window.wbOnPhaseChange();",
                "  await Promise.resolve();",
                "  const verifyDpBody = lastBody();",
                f"  window.wbPinRegime({mixed_idx}, 'A');",
                "  window.wbOnControl();",
                "  await Promise.resolve();",
                "  const mixedBody = lastBody();",
                "  print(JSON.stringify({",
                "    untouchedVmem, untouchedLbl, editedVmem, editedLbl,",
                "    edited60IsExact, restoredVmemIsNull, verifyDpBody, mixedBody,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    qwen_out = _expect_dict(json.loads(_run_workbench_js(js_bin, qwen_driver)))
    assert qwen_out["untouchedVmem"] is None
    assert qwen_out["untouchedLbl"] == "52.0 MiB"
    assert qwen_out["editedVmem"] == pytest.approx(32.0)
    assert qwen_out["editedLbl"] == "32.0 MiB"
    assert qwen_out["edited60IsExact"] is True
    assert qwen_out["restoredVmemIsNull"] is True
    expected_batch = 32
    expected_isl = 4096
    assert _expect_dict(qwen_out["verifyDpBody"])["batch"] == expected_batch
    assert _expect_dict(qwen_out["mixedBody"])["isl"] == expected_isl

    hr_state = _WorkbenchServerState(profile, chip_spec, base_workload=ring_headroom_wl)
    rt_status, rt_body = _dispatch_post_route(
        hr_state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 4,
            "vmem_fit_headroom": True,
            "vmem_budget_mib": qwen_out["untouchedVmem"],
        },
    )
    assert rt_status == HTTP_STATUS_OK
    assert _expect_dict(rt_body["report"])["vmem_budget_mib"] == pytest.approx(52.0)
    return hr_seed, hr_html


def _assert_kimi_phase_layout_switch_js_roundtrip(
    tmp_path: Path, js_bin: str, chip_spec: advisor.ChipSpec, js_source: str
) -> None:
    """Assert kimi-k3 Chunked Prefill -> decode switches to decode phase_layouts."""
    kimi_profile = advisor.resolve_model_profile("kimi-k3")
    kimi_sweep = advisor.advise_regimes(kimi_profile, chip_spec)
    kimi_html = advisor.render_workbench_html(
        kimi_profile, chip_spec, kimi_sweep, mode="live"
    )
    kimi_match = ADVISOR_DATA_RE.search(kimi_html)
    assert kimi_match is not None
    kimi_seed = _expect_dict(json.loads(kimi_match.group(1).replace("<\\/", "</")))
    chunk_idx = next(
        idx
        for idx, reg in enumerate(_expect_list(kimi_seed["regimes"]))
        if str(_expect_dict(reg)["label"]).startswith("Chunked Prefill")
    )
    kimi_fetch_js = "\n".join(
        [
            "const kimiPosts = [];",
            f"const KIMI_EVAL = {json.dumps(kimi_seed['default_eval'])};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  kimiPosts.push({ route, body });",
            "  return { ok: true, json: async () => KIMI_EVAL };",
            "};",
        ]
    )
    kimi_preamble = _browser_dom_preamble(
        kimi_seed, kimi_html, mock_fetch_js=kimi_fetch_js
    )
    kimi_driver = tmp_path / "gjs_kimi_phase_switch.js"
    kimi_driver.write_text(
        "\n".join(
            [
                *kimi_preamble,
                js_source,
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                f"  window.wbPinRegime({chunk_idx}, 'A');",
                "  byId('ctl-phase').value = 'decode';",
                "  window.wbOnPhaseChange();",
                "  await Promise.resolve();",
                "  const decodeAfterPrefill = kimiPosts[kimiPosts.length - 1].body;",
                "  print(JSON.stringify({ decodeAfterPrefill }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    kimi_out = _expect_dict(json.loads(_run_workbench_js(js_bin, kimi_driver)))
    decode_body = _expect_dict(kimi_out["decodeAfterPrefill"])
    expected_mesh = 32
    assert decode_body["tp"] == expected_mesh
    assert decode_body["ep"] == expected_mesh
    assert decode_body["dcp"] == expected_mesh
    assert decode_body["pcp"] == 1
    assert decode_body["layer_groups"] == []
    kimi_eval = advisor.workbench.evaluate_workbench_payload(
        kimi_profile, decode_body, chip_spec
    )
    assert not str(_expect_dict(kimi_eval["report"])["verdict"]).startswith(
        "invalid_config("
    )


def test_workbench_js_vmem_phase_switch_and_top_bar_via_gjs(tmp_path: Path) -> None:
    """Verify VMEM edits, phase layout switches, and top-bar rendering via gjs."""
    js_bin = _require_js_runtime()

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    js_source = advisor.assets.load_workbench_js()

    hr_seed, hr_html = _assert_qwen_vmem_headroom_and_mixed_isl_js_roundtrip(
        tmp_path, js_bin, profile, chip_spec, js_source
    )
    _assert_kimi_phase_layout_switch_js_roundtrip(
        tmp_path, js_bin, chip_spec, js_source
    )

    # renderTopBar displays rep.metrics.achievable_gain_pct.value on pp=8.
    pp8_eval = _expect_dict(
        json.loads(
            json.dumps(
                advisor.workbench.evaluate_workbench_payload(
                    profile,
                    advisor.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pp=8),
                    chip_spec,
                )
            )
        )
    )
    expected_ach_pct = float(
        _expect_dict(
            _expect_dict(_expect_dict(pp8_eval["report"])["metrics"])[
                "achievable_gain_pct"
            ]
        )["value"]
    )
    pp8_seed = json.loads(json.dumps(hr_seed))
    pp8_seed["default_eval"] = pp8_eval
    pp8_seed["regime_evals"][0] = pp8_eval
    pp8_driver = tmp_path / "gjs_pp8_topbar.js"
    pp8_driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(pp8_seed, hr_html),
                js_source,
                "print(JSON.stringify({",
                "  summaryHtml:",
                "    document.getElementById('wb-verdict-summary').innerHTML,",
                "}));",
            ]
        ),
        encoding="utf-8",
    )
    pp8_res = _expect_dict(json.loads(_run_workbench_js(js_bin, pp8_driver)))
    assert f"({expected_ach_pct:.1f}% achievable)" in str(pp8_res["summaryHtml"])


def test_workbench_arena_infeasible_not_overflow_and_phase_cell_min_reset_gjs(
    tmp_path: Path,
) -> None:
    """Verify non-overflow infeasibles label INFEASIBLE and cell select resets min."""
    js_bin = _require_js_runtime()

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))

    mixed_phase_map = advisor.workbench.build_phase_map_payload(
        profile,
        chip_spec,
        sweep,
        options=advisor.workbench.PhaseMapOptions(phase="mixed"),
    )
    mixed_cell = next(
        _expect_dict(cell)
        for cell in _expect_list(mixed_phase_map["cells"])
        if _expect_dict(cell)["tokens"] == MIN_MIXED_GRID_TOKENS
        and _expect_dict(cell)["context"] == QWEN_CONTEXT_4K
    )
    assert mixed_cell["chunk_size"] == 1

    verify_idx = next(
        idx
        for idx, reg in enumerate(_expect_list(seed["regimes"]))
        if _expect_dict(_expect_dict(reg)["workload"])["phase"] == "verify"
    )
    mock_fetch_js = "\n".join(
        [
            "const postedPayloads = [];",
            f"const MOCK_EVAL = {json.dumps(seed['default_eval'])};",
            f"const MOCK_MIXED_MAP = {json.dumps(mixed_phase_map)};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  postedPayloads.push({ route, body });",
            "  if (route === '/api/phase_map') {",
            "    return { ok: true, json: async () => MOCK_MIXED_MAP };",
            "  }",
            "  return { ok: true, json: async () => MOCK_EVAL };",
            "};",
        ]
    )
    driver = tmp_path / "gjs_arena_infeasible_and_min_reset.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed, wb_html, mock_fetch_js=mock_fetch_js),
                advisor.assets.load_workbench_js(),
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const flush = async () => {",
                "    for (let i = 0; i < 8; i++) await Promise.resolve();",
                "  };",
                "  window.wbPinRegime(0, 'A');",
                "  byId('ctl-arena-scope').value = 'layer_group';",
                "  window.wbOnArenaScope();",
                "  const layerGroupSvg = byId('wb-vmem-arena-svg').innerHTML;",
                "  window.wbSetStageTab('phase');",
                "  await flush();",
                "  window.wbSetStageTab('arena');",
                f"  window.wbPinRegime({verify_idx}, 'A');",
                "  const verifyMin = byId('ctl-seq-tokens').min;",
                "  window.wbSelectPhaseCell("
                f"{MIN_MIXED_GRID_TOKENS}, {QWEN_CONTEXT_4K});",
                "  await flush();",
                "  const afterMixedMin = byId('ctl-seq-tokens').min;",
                "  const afterMixedVal = byId('ctl-seq-tokens').value;",
                "  const mixedAdvise = postedPayloads.filter(",
                "    (p) => p.route === '/api/advise'",
                "  ).slice(-1)[0].body;",
                "  print(JSON.stringify({",
                "    layerGroupSvg, verifyMin, afterMixedMin,",
                "    afterMixedVal, mixedAdvise,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    res = _expect_dict(json.loads(_run_workbench_js(js_bin, driver)))
    layer_group_svg = str(res["layerGroupSvg"])
    assert "#EF4444" in layer_group_svg
    assert "[INFEASIBLE:" in layer_group_svg
    assert "[OVERFLOW]" not in layer_group_svg
    assert res["verifyMin"] == "2"
    assert res["afterMixedMin"] == "1"
    assert res["afterMixedVal"] == "1"
    assert _expect_dict(res["mixedAdvise"])["chunk_size"] == 1


def _build_calibrated_b64_and_seed(
    tmp_path: Path, profile: advisor.ModelProfile, chip_spec: advisor.ChipSpec
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Build prior batch=64 eval, calibrated batch=64 eval, and calibrated seed."""
    b64_wl = advisor.WorkloadSpec(phase="decode", batch=64, tp=8, ep=8, dcp=4)
    prior_b64_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(profile, b64_wl, chip_spec)
        )
    )
    xplane_path = tmp_path / "cal.xplane.pb"
    xplane_path.write_bytes(_build_xplane_bytes(synthetic_default=True))
    cal_json_path = tmp_path / "cal.json"
    advisor.calibrate_trace(
        xplane_path,
        cal_json_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )
    meas = advisor.load_measurements(cal_json_path)
    cal_sweep = advisor.advise_regimes(
        profile,
        chip_spec,
        options=advisor.RegimeSweepOptions(measurements=meas),
    )
    cal_html = advisor.render_workbench_html(profile, chip_spec, cal_sweep, mode="live")
    cal_match = ADVISOR_DATA_RE.search(cal_html)
    assert cal_match is not None
    cal_seed = _expect_dict(json.loads(cal_match.group(1).replace("<\\/", "</")))
    cal_b64_eval = json.loads(
        json.dumps(
            advisor.workbench.evaluate_workbench_payload(
                profile, b64_wl, chip_spec, measurements=meas
            )
        )
    )
    return _expect_dict(prior_b64_eval), _expect_dict(cal_b64_eval), cal_seed


def test_workbench_calibration_upload_preserves_custom_compare_gjs(
    tmp_path: Path,
) -> None:
    """Verify calibration upload re-evaluates custom B instead of overwriting it."""
    js_bin = _require_js_runtime()

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    prior_sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(
        profile, chip_spec, prior_sweep, mode="live"
    )
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    prior_seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))
    prior_b64_eval, cal_b64_eval, cal_seed = _build_calibrated_b64_and_seed(
        tmp_path, profile, chip_spec
    )
    cal_b4_floor = float(
        _expect_dict(_expect_list(cal_seed["regimes"])[0])["step_bound_us"]
    )
    cal_b64_rep = _expect_dict(cal_b64_eval["report"])
    cal_b64_rec = next(
        _expect_dict(sc)
        for sc in _expect_list(cal_b64_rep["scopes"])
        if _expect_dict(sc)["scope"] == cal_b64_rep["recommended_scope"]
    )
    cal_b64_floor = float(cal_b64_rec["step_bound_us"])
    assert abs(cal_b64_floor - cal_b4_floor) > 1.0

    mock_fetch_js = "\n".join(
        [
            "const calls = [];",
            "let calibrated = false;",
            f"const PRIOR_B64 = {json.dumps(prior_b64_eval)};",
            f"const CAL_B64 = {json.dumps(cal_b64_eval)};",
            f"const CAL_SEED = {json.dumps(cal_seed)};",
            "var btoa = (s) => s;",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  calls.push({ route, body, calibrated });",
            "  if (route === '/api/calibrate') {",
            "    calibrated = true;",
            "    return { ok: true, json: async () => ({",
            "      measurements_source: CAL_SEED.measurements_source,",
            "      regimes: CAL_SEED.regimes,",
            "      regime_evals: CAL_SEED.regime_evals,",
            "    }) };",
            "  }",
            "  if (route === '/api/phase_map') {",
            "    return { ok: true, json: async () => CAL_SEED.phase_map };",
            "  }",
            "  if (Number(body.batch) === 64) {",
            "    return { ok: true, json: async () => (",
            "      calibrated ? CAL_B64 : PRIOR_B64",
            "    ) };",
            "  }",
            "  const evals = calibrated ? CAL_SEED.regime_evals : [];",
            "  return { ok: true, json: async () => evals[1] || CAL_B64 };",
            "};",
        ]
    )
    driver = tmp_path / "gjs_cal_custom_compare.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(
                    prior_seed, wb_html, mock_fetch_js=mock_fetch_js
                ),
                advisor.assets.load_workbench_js(),
                "const calFile = {",
                "  name: 'cal.xplane.pb',",
                "  arrayBuffer: async () => new Uint8Array([1, 2]).buffer,",
                "};",
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const flush = async () => {",
                "    for (let i = 0; i < 8; i++) await Promise.resolve();",
                "  };",
                "  window.wbPinRegime(0, 'A');",
                "  byId('ctl-batch').value = '64';",
                "  window.wbOnControl();",
                "  await flush();",
                "  window.wbPinRegime(1, 'B');",
                "  window.wbSwapAB();",
                "  await window.wbUploadCalibrationFile(calFile);",
                "  await flush();",
                "  window.wbSwapAB();",
                "  print(JSON.stringify({",
                "    batchLabel: byId('lbl-batch').textContent,",
                "    kpiFloor: byId('wb-kpi-floor').textContent,",
                "    postCalAdviseBatches: calls",
                "      .filter((c) => c.calibrated && c.route === '/api/advise')",
                "      .map((c) => Number(c.body.batch)),",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    out = _expect_dict(json.loads(_run_workbench_js(js_bin, driver)))
    assert out["batchLabel"] == "64"
    assert f"{cal_b64_floor:.1f} us" in str(out["kpiFloor"])
    assert CAL_CUSTOM_BATCH in _expect_list(out["postCalAdviseBatches"])


def test_compute_waterfall_bars_rejects_mismatched_microbatches() -> None:
    """Verify Python compute_waterfall_bars matches JS microbatches guard."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    rep_mb2 = advisor.advise(
        profile,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=4,
            isl=256,
            chunk_size=0,
            microbatches=2,
            tp=8,
            ep=8,
        ),
        chip_spec,
    )
    rep_mb4 = advisor.advise(
        profile,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=4,
            isl=256,
            chunk_size=0,
            microbatches=4,
            tp=8,
            ep=8,
        ),
        chip_spec,
    )
    rep_mb2_b8 = advisor.advise(
        profile,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=8,
            isl=256,
            chunk_size=0,
            microbatches=2,
            tp=8,
            ep=8,
        ),
        chip_spec,
    )
    assert rep_mb2.step_floor_kind == "microbatch"
    assert rep_mb4.step_floor_kind == "microbatch"
    assert rep_mb2.microbatches == PREFILL_MB_LOW
    assert rep_mb4.microbatches == PREFILL_MB_HIGH
    with pytest.raises(errors.MegakernelConfigError):
        advisor.workbench.compute_waterfall_bars(rep_mb2, rep_mb4)
    same_mb_bars = advisor.workbench.compute_waterfall_bars(rep_mb2, rep_mb2_b8)
    assert same_mb_bars.target_scope == rep_mb2.recommended_scope


def test_phase_map_syncs_mesh_and_empty_regimes_reset_sliders_gjs(
    tmp_path: Path,
) -> None:
    """Verify phase cell click restores map mesh and empty-regimes reset works."""
    js_bin = _require_js_runtime()

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))
    pp8_idx = next(
        idx
        for idx, reg in enumerate(_expect_list(seed["regimes"]))
        if _expect_dict(_expect_dict(reg)["workload"])["pp"] == QWEN_PREFILL_PP_8
    )
    mock_fetch_js = "\n".join(
        [
            "const reqs = [];",
            f"const MOCK_EVAL = {json.dumps(seed['default_eval'])};",
            f"const MOCK_MAP = {json.dumps(seed['phase_map'])};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  reqs.push({ route, body });",
            "  if (route === '/api/phase_map') {",
            "    return { ok: true, json: async () => MOCK_MAP };",
            "  }",
            "  return { ok: true, json: async () => MOCK_EVAL };",
            "};",
        ]
    )
    driver = tmp_path / "gjs_phase_mesh_sync.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed, wb_html, mock_fetch_js=mock_fetch_js),
                advisor.assets.load_workbench_js(),
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const flush = async () => {",
                "    for (let i = 0; i < 8; i++) await Promise.resolve();",
                "  };",
                "  window.wbSetStageTab('phase');",
                "  await flush();",
                "  window.wbSetStageTab('arena');",
                f"  window.wbPinRegime({pp8_idx}, 'A');",
                "  window.wbSelectPhaseCell(16, 4096);",
                "  await flush();",
                "  const tpCtl = byId('ctl-tp').value;",
                "  const ppCtl = byId('ctl-pp').value;",
                "  const cellAdvise = reqs.filter(",
                "    (r) => r.route === '/api/advise'",
                "  ).slice(-1)[0].body;",
                "  window.wbSetStageTab('phase');",
                "  await flush();",
                "  const phaseCountBefore = reqs.filter(",
                "    (r) => r.route === '/api/phase_map'",
                "  ).length;",
                f"  window.wbPinRegime({pp8_idx}, 'A');",
                "  await flush();",
                "  const phaseReqsAfterPin = reqs.filter(",
                "    (r) => r.route === '/api/phase_map'",
                "  );",
                "  print(JSON.stringify({",
                "    phaseCountBefore,",
                "    phaseCountAfterPin: phaseReqsAfterPin.length,",
                "    pinPhaseReq: phaseReqsAfterPin.slice(-1)[0].body,",
                "    tpCtl, ppCtl, cellAdvise,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    res = _expect_dict(json.loads(_run_workbench_js(js_bin, driver)))
    assert res["phaseCountAfterPin"] == int(cast("int", res["phaseCountBefore"])) + 1
    assert _expect_dict(res["pinPhaseReq"])["pp"] == QWEN_PREFILL_PP_8
    assert res["tpCtl"] == str(QWEN_TP_EP_8)
    assert res["ppCtl"] == "1"
    cell_advise = _expect_dict(res["cellAdvise"])
    assert cell_advise["tp"] == QWEN_TP_EP_8
    assert cell_advise["ep"] == QWEN_TP_EP_8
    assert cell_advise["pp"] == 1

    empty_seed = json.loads(json.dumps(seed))
    empty_seed["regimes"] = []
    empty_seed["regime_evals"] = []
    empty_driver = tmp_path / "gjs_empty_reset_sliders.js"
    empty_driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(
                    empty_seed, wb_html, mock_fetch_js=mock_fetch_js
                ),
                advisor.assets.load_workbench_js(),
                "(async () => {",
                "  const byId = (id) => document.getElementById(id);",
                "  const flush = async () => {",
                "    for (let i = 0; i < 8; i++) await Promise.resolve();",
                "  };",
                "  byId('ctl-batch').value = '32';",
                "  window.wbOnControl();",
                "  await flush();",
                "  window.wbResetSliders();",
                "  await flush();",
                "  print(JSON.stringify({",
                "    batchVal: byId('ctl-batch').value,",
                "    batchLbl: byId('lbl-batch').textContent,",
                "    lastAdviseBatch: reqs.filter(",
                "      (r) => r.route === '/api/advise'",
                "    ).slice(-1)[0].body.batch,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    empty_res = _expect_dict(json.loads(_run_workbench_js(js_bin, empty_driver)))
    assert empty_res["batchVal"] == "16"
    assert empty_res["batchLbl"] == "16"
    assert empty_res["lastAdviseBatch"] == DEFAULT_RESET_BATCH


def test_serve_precalibrated_pp_guard(tmp_path: Path) -> None:
    """Verify explicit `pp` guards on pre-calibrated `advisor.measurements.v1` JSON."""
    xplane_path = tmp_path / "cal_pp1.xplane.pb"
    xplane_path.write_bytes(_build_xplane_bytes(synthetic_default=True))
    cal_json_path = tmp_path / "m.json"
    advisor.calibrate_trace(
        xplane_path,
        cal_json_path,
        options=advisor.CalibrateOptions(chip="tpu7x", model="qwen3.5-397b"),
    )
    encoded = base64.b64encode(cal_json_path.read_bytes()).decode("ascii")
    prior_doc = json.dumps(
        {
            "schema": advisor.constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "architectural_prior", "pp": 1},
            "ops": {},
        }
    ).encode("utf-8")
    encoded_prior = base64.b64encode(prior_doc).decode("ascii")
    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        bad_status, bad_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {"filename": "m.json", "content_base64": encoded, "pp": 4},
        )
        assert bad_status == HTTP_STATUS_BAD_REQUEST
        assert "incompatible" in str(bad_body.get("error", ""))

        prior_status, _prior_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {"filename": "prior.json", "content_base64": encoded_prior, "pp": 4},
        )
        assert prior_status == HTTP_STATUS_BAD_REQUEST

        ok_status, _ok_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {"filename": "m.json", "content_base64": encoded, "pp": 1},
        )
        assert ok_status == HTTP_STATUS_OK


def test_serve_efficiency_partial_merge_and_none_handling() -> None:
    """Verify nested efficiency merges explicit keys and None leaves base intact."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    base_hbm_eta = 0.5
    override_dense_eta = 0.9
    base_wl = advisor.WorkloadSpec(
        efficiency=advisor.EfficiencySpec(eta_hbm=base_hbm_eta)
    )
    state = _WorkbenchServerState(profile, chip_spec, base_workload=base_wl)

    _, baseline = _dispatch_post_route(
        state, "/api/advise", {"phase": "decode", "batch": 16, "tp": 8, "ep": 8}
    )
    _, top_level = _dispatch_post_route(
        state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "eta_dense": override_dense_eta,
        },
    )
    _, nested = _dispatch_post_route(
        state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "efficiency": {"eta_dense": override_dense_eta},
        },
    )
    _, none_eff = _dispatch_post_route(
        state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "efficiency": None,
            "eta_dense": override_dense_eta,
        },
    )
    assert nested == top_level
    assert none_eff == top_level
    assert baseline != nested


def test_serve_non_nullable_tuning_fields_ignore_none_while_nullable_reset() -> None:
    """Verify None on non-nullable fields inherits base while nullable fields reset."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    custom_kv_split = 4
    custom_budget_mib = 20.0
    base_wl = advisor.WorkloadSpec(
        kv_split=custom_kv_split,
        dma_buffers=CUSTOM_DMA_SLOTS,
        vmem_budget_mib=custom_budget_mib,
    )
    state = _WorkbenchServerState(profile, chip_spec, base_workload=base_wl)

    _, expected = _dispatch_post_route(
        state,
        "/api/advise",
        {"phase": "decode", "batch": 16, "tp": 8, "ep": 8, "dcp": 1},
    )
    _, with_nones = _dispatch_post_route(
        state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "dcp": 1,
            "kv_split": None,
            "dma_buffers": None,
        },
    )
    with_nones_rep = _expect_dict(with_nones["report"])
    assert with_nones_rep["dma_buffers"] == CUSTOM_DMA_SLOTS
    assert with_nones == expected

    _, reset_vmem = _dispatch_post_route(
        state,
        "/api/advise",
        {
            "phase": "decode",
            "batch": 16,
            "tp": 8,
            "ep": 8,
            "dcp": 1,
            "vmem_budget_mib": None,
        },
    )
    reset_rep = _expect_dict(reset_vmem["report"])
    assert float(cast("float", reset_rep["vmem_budget_mib"])) > custom_budget_mib


def test_serve_calibrate_rejects_pp_exceeding_non_preset_num_layers() -> None:
    """Verify POST /api/calibrate rejects pp > num_layers for custom profiles."""
    base_profile = advisor.resolve_model_profile("qwen3.5-397b")
    bad_pp = base_profile.num_layers + 1
    custom_profile = dataclasses.replace(base_profile, name="custom-qwen-test")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    state = _WorkbenchServerState(custom_profile, chip_spec)
    encoded = base64.b64encode(_build_xplane_bytes(synthetic_default=True)).decode(
        "ascii"
    )
    with pytest.raises(errors.MegakernelConfigError, match="exceeds model num_layers"):
        _dispatch_post_route(
            state,
            "/api/calibrate",
            {"filename": "custom.xplane.pb", "content_base64": encoded, "pp": bad_pp},
        )


def test_swap_ab_refreshes_phase_map_when_phase_tab_open_gjs(tmp_path: Path) -> None:
    """Verify wbSwapAB re-requests /api/phase_map when the 2D Phase Map tab is open."""
    js_bin = _require_js_runtime()

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))
    pp8_idx = next(
        idx
        for idx, reg in enumerate(_expect_list(seed["regimes"]))
        if _expect_dict(_expect_dict(reg)["workload"])["pp"] == QWEN_PREFILL_PP_8
    )
    mock_fetch_js = "\n".join(
        [
            "const reqs = [];",
            f"const MOCK_EVAL = {json.dumps(seed['default_eval'])};",
            f"const MOCK_MAP = {json.dumps(seed['phase_map'])};",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  reqs.push({ route, body });",
            "  if (route === '/api/phase_map') {",
            "    return { ok: true, json: async () => MOCK_MAP };",
            "  }",
            "  return { ok: true, json: async () => MOCK_EVAL };",
            "};",
        ]
    )
    driver = tmp_path / "gjs_swap_phase_refresh.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed, wb_html, mock_fetch_js=mock_fetch_js),
                advisor.assets.load_workbench_js(),
                "(async () => {",
                "  const flush = async () => {",
                "    for (let i = 0; i < 8; i++) await Promise.resolve();",
                "  };",
                "  window.wbPinRegime(0, 'A');",
                f"  window.wbPinRegime({pp8_idx}, 'B');",
                "  window.wbSetStageTab('phase');",
                "  await flush();",
                "  const beforeSwap = reqs.filter(",
                "    (r) => r.route === '/api/phase_map'",
                "  ).length;",
                "  window.wbSwapAB();",
                "  await flush();",
                "  const phaseReqs = reqs.filter((r) => r.route === '/api/phase_map');",
                "  print(JSON.stringify({",
                "    beforeSwap,",
                "    afterSwap: phaseReqs.length,",
                "    lastPhaseReq: phaseReqs.slice(-1)[0].body,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    res = _expect_dict(json.loads(_run_workbench_js(js_bin, driver)))
    assert res["afterSwap"] == int(cast("int", res["beforeSwap"])) + 1
    assert _expect_dict(res["lastPhaseReq"])["pp"] == QWEN_PREFILL_PP_8


def _assert_advise_step_measured(
    host: str,
    port: int,
    payload: dict[str, object],
    *,
    expected_confidence: str,
) -> dict[str, object]:
    """Post `/api/advise` and assert `confidence` matches `expected_confidence`."""
    status, body = _post_json(host, port, "/api/advise", payload)
    assert status == HTTP_STATUS_OK
    report = _expect_dict(body["report"])
    assert report["confidence"] == expected_confidence
    return report


def test_serve_api_calibrate_with_source_dims_preserves_measured_step_time() -> None:
    """Verify `/api/calibrate` stamps effective source dims for measured step time."""
    perfetto_bytes = json.dumps(_build_perfetto_trace(synthetic_default=True)).encode(
        "utf-8"
    )
    encoded_trace = base64.b64encode(perfetto_bytes).decode("ascii")

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        bad_tp_status, bad_tp_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "trace.json",
                "content_base64": encoded_trace,
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "tp": SOURCE_DIM_BAD_TP_3,
            },
        )
        assert bad_tp_status == HTTP_STATUS_BAD_REQUEST
        assert "power of 2" in str(bad_tp_body.get("error", ""))

        cal_status, cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "trace.json",
                "content_base64": encoded_trace,
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "tp": SOURCE_DIM_TP_8,
                "ep": SOURCE_DIM_EP_8,
                "dp": 1,
                "pp": 1,
                "dcp": 1,
                "pcp": 1,
                "scope": "per_op",
            },
        )
        assert cal_status == HTTP_STATUS_OK
        cal_source = _expect_dict(_expect_dict(cal_body["measurements"])["source"])
        assert cal_source["batch"] == SOURCE_DIM_BATCH_16
        assert cal_source["tp"] == SOURCE_DIM_TP_8
        assert cal_source["ep"] == SOURCE_DIM_EP_8

        adv_report = _assert_advise_step_measured(
            host,
            port,
            {
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "context": QWEN_CONTEXT_4K,
                "tp": SOURCE_DIM_TP_8,
                "ep": SOURCE_DIM_EP_8,
                "dp": 1,
                "pp": 1,
                "dcp": 1,
                "pcp": 1,
            },
            expected_confidence="validated_end_to_end",
        )
        assert adv_report["gain_basis"] == "calibrated_whole_server_e2e"
        adv_metrics = _expect_dict(adv_report["metrics"])
        assert _expect_dict(adv_metrics["per_op_step_us"])["tag"] == "MEASURED"

        mismatch_report = _assert_advise_step_measured(
            host,
            port,
            {
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_32,
                "context": QWEN_CONTEXT_4K,
                "tp": SOURCE_DIM_TP_8,
                "ep": SOURCE_DIM_EP_8,
                "dp": 1,
                "pp": 1,
            },
            expected_confidence="bounded",
        )
        assert any(
            str(flag).startswith("workload_measurements_dropped(")
            for flag in _expect_list(mismatch_report["flags"])
        )

        # Decode TP1 x DCP4 (inactive PCP2) normalizes to eff_tp=4, eff_dcp=4, pcp=1.
        dcp_cal_status, dcp_cal_body = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "trace_dcp.json",
                "content_base64": encoded_trace,
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "tp": SOURCE_DIM_TP_1,
                "ep": SOURCE_DIM_EP_4,
                "dp": 1,
                "pp": 1,
                "dcp": SOURCE_DIM_DCP_4,
                "pcp": SOURCE_DIM_PCP_2,
                "scope": "per_op",
            },
        )
        assert dcp_cal_status == HTTP_STATUS_OK
        dcp_source = _expect_dict(_expect_dict(dcp_cal_body["measurements"])["source"])
        assert dcp_source["tp"] == SOURCE_DIM_DCP_4
        assert dcp_source["dcp"] == SOURCE_DIM_DCP_4
        assert dcp_source["pcp"] == 1

        dcp_report = _assert_advise_step_measured(
            host,
            port,
            {
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "context": QWEN_CONTEXT_4K,
                "tp": SOURCE_DIM_TP_1,
                "ep": SOURCE_DIM_EP_4,
                "dp": 1,
                "pp": 1,
                "dcp": SOURCE_DIM_DCP_4,
                "pcp": SOURCE_DIM_PCP_2,
            },
            expected_confidence="validated_end_to_end",
        )
        dcp_metrics = _expect_dict(dcp_report["metrics"])
        assert _expect_dict(dcp_metrics["per_op_step_us"])["tag"] == "MEASURED"


def test_serve_calibrate_source_override_validation_and_axis_grid() -> None:
    """Verify calibration override errors and 288-cell effective-axis parity grid."""
    bad_bodies: tuple[tuple[dict[str, object], str], ...] = (
        ({"batch": 0}, "batch must be >= 1"),
        ({"batch": True}, "batch must be >= 1"),
        ({"ep": 0}, "ep must be >= 1"),
        ({"dp": 0}, "dp must be >= 1"),
        ({"pp": 0}, "pp must be >= 1"),
        ({"tp": SOURCE_DIM_BAD_TP_3}, "tp must be a power of 2"),
        ({"dcp": SOURCE_DIM_BAD_TP_3}, "dcp must be a power of 2"),
        ({"pcp": SOURCE_DIM_BAD_TP_3}, "pcp must be a power of 2"),
        ({"scope": ""}, "scope must be one of"),
        ({"scope": "bogus"}, "scope must be one of"),
    )
    for bad_body, expected_err in bad_bodies:
        with pytest.raises(errors.MegakernelConfigError, match=expected_err):
            _parse_calibrate_source_overrides(bad_body)

    profile = advisor.resolve_model_profile("qwen3.5-397b")
    phases: tuple[advisor.specs.Phase, ...] = ("decode", "verify", "prefill", "mixed")
    cells_checked = 0
    for phase, tp, dcp, pcp, pp in itertools.product(
        phases,
        (1, 2, 4, 8),
        (1, 2, 4),
        (1, 2, 4),
        (1, LIVE_PP_STAGE_COUNT),
    ):
        overrides = _CalibrateSourceOverrides(
            phase=phase,
            batch=SOURCE_DIM_BATCH_16,
            tp=tp,
            ep=SOURCE_DIM_EP_8,
            dp=1,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
            scope="per_op",
        )
        eff_tp, eff_dcp, eff_pcp = _resolve_effective_trace_axes(overrides, phase)
        meas = advisor.specs.MeasurementsData(
            source_desc="grid_trace",
            source_kind="xplane",
            source_chip="tpu7x",
            source_model=profile.name,
            source_phase=phase,
            source_batch=SOURCE_DIM_BATCH_16,
            source_tp=eff_tp,
            source_ep=SOURCE_DIM_EP_8,
            source_dp=1,
            source_pp=pp,
            source_dcp=eff_dcp,
            source_pcp=eff_pcp,
            source_scope="per_op",
            step_unit=("per_stage" if pp > 1 else ""),
            step_time_us=1200.0,
        )
        workload = advisor.WorkloadSpec(
            phase=phase,
            batch=SOURCE_DIM_BATCH_16,
            tp=tp,
            ep=SOURCE_DIM_EP_8,
            dp=1,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
        )
        scoped = advisor.measurements_for_workload(
            meas,
            workload,
            profile=profile,
            chip_name="tpu7x",
            require_source_dims=True,
        )
        assert scoped is not None
        assert scoped.step_time_us == meas.step_time_us
        cells_checked += 1
    assert cells_checked == AXIS_PARITY_GRID_CELLS


def test_serve_api_calibrate_rejects_conflicting_precalibrated_source_dims() -> None:
    """Verify pre-calibrated JSON upload validates overrides and rejects conflicts."""
    precal_doc = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "xplane",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
            "phase": "decode",
            "batch": SOURCE_DIM_BATCH_16,
            "tp": SOURCE_DIM_DCP_4,
            "ep": SOURCE_DIM_EP_4,
            "dp": 1,
            "pp": 1,
            "dcp": SOURCE_DIM_DCP_4,
            "pcp": 1,
            "scope": "per_op",
        },
        "launch_gap_us": {"p50": 1.4, "p90": 2.1, "n": 40},
        "step_time_us": {"p50": 1800.0, "p90": 1950.0, "n": 20},
    }
    encoded_json = base64.b64encode(json.dumps(precal_doc).encode("utf-8")).decode(
        "ascii"
    )
    prior_doc = {
        "schema": "advisor.measurements.v1",
        "source": {
            "kind": "architectural_prior",
            "chip": "tpu7x",
            "model": "qwen3.5-397b",
        },
    }
    encoded_prior = base64.b64encode(json.dumps(prior_doc).encode("utf-8")).decode(
        "ascii"
    )

    with _running_workbench_server(model_slug="qwen3.5-397b") as (host, port):
        # Re-uploading decode TP1 x DCP4 (pcp=2) normalizes to tp=4, dcp=4, pcp=1.
        ok_status, _ = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "calibrated.json",
                "content_base64": encoded_json,
                "phase": "decode",
                "batch": SOURCE_DIM_BATCH_16,
                "tp": SOURCE_DIM_TP_1,
                "ep": SOURCE_DIM_EP_4,
                "dp": 1,
                "dcp": SOURCE_DIM_DCP_4,
                "pcp": SOURCE_DIM_PCP_2,
                "scope": "per_op",
            },
        )
        assert ok_status == HTTP_STATUS_OK

        for extra, expected_key in (
            ({"batch": SOURCE_DIM_BATCH_32}, "source_batch"),
            ({"tp": SOURCE_DIM_TP_8}, "source_tp"),
            ({"ep": SOURCE_DIM_EP_8}, "source_ep"),
            ({"dp": DP_PREFILL_SIZE}, "source_dp"),
            ({"dcp": 1}, "source_dcp"),
            ({"scope": "single_layer"}, "source_scope"),
        ):
            conflict_status, conflict_body = _post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "calibrated.json",
                    "content_base64": encoded_json,
                    **extra,
                },
            )
            assert conflict_status == HTTP_STATUS_BAD_REQUEST
            assert expected_key in str(conflict_body.get("error", ""))

        # Uppercase source.phase="PREFILL" normalizes dcp=4 -> eff_dcp=1 cleanly.
        prefill_upper_doc = {
            **precal_doc,
            "source": {
                **precal_doc["source"],
                "phase": "PREFILL",
                "tp": SOURCE_DIM_DCP_4,
                "dcp": 1,
                "pcp": SOURCE_DIM_TP_8,
            },
        }
        encoded_upper_prefill = base64.b64encode(
            json.dumps(prefill_upper_doc).encode("utf-8")
        ).decode("ascii")
        upper_status, _ = _post_json(
            host,
            port,
            "/api/calibrate",
            {
                "filename": "prefill_upper.json",
                "content_base64": encoded_upper_prefill,
                "tp": SOURCE_DIM_DCP_4,
                "dcp": SOURCE_DIM_DCP_4,
                "pcp": SOURCE_DIM_TP_8,
            },
        )
        assert upper_status == HTTP_STATUS_OK

        for prior_extra, expected_text in (
            ({"phase": "decode"}, "architectural prior"),
            ({"batch": SOURCE_DIM_BATCH_16}, "source_batch"),
        ):
            prior_status, prior_body = _post_json(
                host,
                port,
                "/api/calibrate",
                {
                    "filename": "prior.json",
                    "content_base64": encoded_prior,
                    **prior_extra,
                },
            )
            assert prior_status == HTTP_STATUS_BAD_REQUEST
            assert expected_text in str(prior_body.get("error", ""))


def test_run_workbench_server_opens_browser_after_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `run_workbench_server` opens browser only after `serve_forever` starts."""
    serve_entered = threading.Event()
    entered_before_open: list[bool] = []
    opened_status: list[int] = []
    opened_errors: list[Exception] = []
    active_server: list[_WorkbenchHTTPServer] = []

    orig_create = advisor.serve.create_workbench_server
    orig_serve_forever = ThreadingHTTPServer.serve_forever

    def _capture_create(
        *,
        model: str | advisor.ModelProfile,
        chip: str | advisor.ChipSpec = advisor.constants.DEFAULT_CHIP,
        host: str | None = None,
        port: int | None = None,
        options: advisor.WorkbenchServerOptions | None = None,
    ) -> _WorkbenchHTTPServer:
        """Capture the live server instance so the test callback can shut it down."""
        server = orig_create(
            model=model,
            chip=chip,
            host=host,
            port=port,
            options=options,
        )
        active_server.append(server)
        return server

    def _spy_serve_forever(server: ThreadingHTTPServer) -> None:
        """Mark accept-loop entry and run with a short poll interval for fast tests."""
        if opened_errors or (entered_before_open and not entered_before_open[-1]):
            raise KeyboardInterrupt
        serve_entered.set()
        orig_serve_forever(server, poll_interval=TEST_POLL_INTERVAL_S)

    def _probe_browser_open(url: str) -> bool:
        """Verify the server answers HTTP 200 inside the browser-open callback."""
        entered = serve_entered.is_set()
        entered_before_open.append(entered)
        try:
            host_port = url.removeprefix("http://").rstrip("/")
            host_name, port_str = host_port.rsplit(":", 1)
            conn = http.client.HTTPConnection(
                host_name, int(port_str), timeout=BROWSER_PROBE_TIMEOUT_S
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

    monkeypatch.setattr(advisor.serve, "create_workbench_server", _capture_create)
    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", _spy_serve_forever)
    monkeypatch.setattr(advisor.serve.webbrowser, "open", _probe_browser_open)

    exit_code = advisor.serve.run_workbench_server(
        model="qwen3.5-397b",
        chip="tpu7x",
        options=advisor.serve.WorkbenchServerOptions(
            host="127.0.0.1",
            port=0,
            open_browser=True,
        ),
    )
    assert exit_code == 0
    assert entered_before_open == [True]
    assert not opened_errors
    assert opened_status == [HTTP_STATUS_OK]


def test_workbench_js_runner_supports_node_and_gjs_shim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify shared JS runner resolves `node`/`nodejs`/`gjs` and injects `print`."""
    for target_candidate, target_path in (
        ("node", "/usr/bin/node"),
        ("nodejs", "/usr/bin/nodejs"),
        ("gjs", "/usr/bin/gjs"),
    ):
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name, cand=target_candidate, path=target_path: (
                path if name == cand else None
            ),
        )
        assert _find_js_runtime() == target_path

    monkeypatch.setattr(shutil, "which", {}.get)
    assert _find_js_runtime() is None

    driver = tmp_path / "shim_probe.js"
    driver.write_text("print(JSON.stringify({ok: true}));\n", encoding="utf-8")
    wrapped = _wrap_js_driver_for_runtime(driver)
    wrapped_text = wrapped.read_text(encoding="utf-8")
    assert "globalThis.print" in wrapped_text
    assert "print(JSON.stringify({ok: true}));" in wrapped_text

    invoked: list[tuple[str, Path]] = []

    async def _fake_exec_ok(exe: str, script_path: Path) -> tuple[int, str, str]:
        """Record wrapped script execution and return synthetic JSON output."""
        invoked.append((exe, script_path))
        return 0, '{"ok": true}\n', ""

    async def _fake_exec_fail(exe: str, script_path: Path) -> tuple[int, str, str]:
        """Simulate non-zero JS exit code to verify failure propagation."""
        invoked.append((exe, script_path))
        return 1, "", "syntax error"

    monkeypatch.setattr(sys.modules[__name__], "_exec_script", _fake_exec_ok)
    assert json.loads(_run_workbench_js("/usr/bin/node", driver)) == {"ok": True}
    assert invoked[-1][0] == "/usr/bin/node"
    assert "globalThis.print" in invoked[-1][1].read_text(encoding="utf-8")

    monkeypatch.setattr(sys.modules[__name__], "_exec_script", _fake_exec_fail)
    with pytest.raises(AssertionError, match="node exited 1: syntax error"):
        _run_workbench_js("/usr/bin/node", driver)


def test_workbench_displays_confidence_and_filtered_warning_flags() -> None:
    """Verify SSR HTML, seed constants, and `_visible_report_flags` parity grid."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))

    assert seed["hidden_table_flags"] == sorted(advisor.report.HIDDEN_TABLE_FLAGS)
    assert seed["mega_only_flags"] == sorted(advisor.report.MEGA_ONLY_FLAGS)
    assert seed["confidence_prov_tags"] == CONFIDENCE_PROV_TAG
    assert 'id="wb-warn-banner"' in wb_html
    assert 'id="ctl-cal-stamp-workload"' in wb_html
    assert 'id="wb-cal-source-preview"' in wb_html
    assert "Confidence:" in wb_html

    base_eval = _expect_dict(seed["default_eval"])
    base_rep = dict(_expect_dict(base_eval["report"]))
    for confidence, expected_tag in CONFIDENCE_PROV_TAG.items():
        _, _, summary = _initial_shell_fields({**base_rep, "confidence": confidence})
        assert confidence in summary
        assert f"prov-tag-{expected_tag}" in summary

    known_flags: tuple[str, ...] = (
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
    for scope, hbm_fits in itertools.product(
        ("per_op", "single_layer", "layer_group", "whole_step"),
        (True, False),
    ):
        rep_grid: dict[str, object] = {
            **base_rep,
            "recommended_scope": scope,
            "hbm_fits": hbm_fits,
            "flags": list(known_flags),
        }
        visible = _visible_report_flags(rep_grid)
        pills_html = _render_flags_pills(
            known_flags, recommended_scope=scope, hbm_fits=hbm_fits
        )
        pill_texts = re.findall(r'<span class="flag-pill">([^<]+)</span>', pills_html)
        assert visible == pill_texts
        warn_text = _initial_warn_banner_text(rep_grid)
        assert warn_text == (f"Warnings: {' | '.join(visible)}" if visible else "")

    # `hbm_fits=None` matches JS `rep.hbm_fits !== false` (keeps `hbm_pool_overflow`).
    assert _visible_report_flags(
        {
            "recommended_scope": "per_op",
            "hbm_fits": None,
            "flags": ["hbm_pool_overflow"],
        }
    ) == ["hbm_pool_overflow"]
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


def _build_confidence_flags_js_fixture(
    seed: dict[str, object],
) -> tuple[dict[str, object], str, str]:
    """Build 3-regime confidence/flags seed, mock fetch JS, and precal JSON bytes."""
    base_eval = _expect_dict(seed["default_eval"])
    base_rep = dict(_expect_dict(base_eval["report"]))
    rep_cases: list[dict[str, object]] = [
        {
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
        {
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
        {
            **base_rep,
            "recommended_scope": "per_op",
            "hbm_fits": True,
            "confidence": "prior_only",
            "flags": ["core_limits_pinned"],
        },
    ]
    seed_case = dict(seed)
    seed_case["regime_evals"] = [
        {"report": rep, "waterfall": base_eval["waterfall"]} for rep in rep_cases
    ]
    seed_case["default_eval"] = seed_case["regime_evals"][0]
    seed_case["regimes"] = list(_expect_list(seed["regimes"]))[:CONFIDENCE_REGIME_COUNT]

    default_eval_json = json.dumps(seed_case["default_eval"])
    mock_fetch_js = "\n".join(
        [
            "const calBodies = [];",
            "var btoa = (s) => s;",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  if (route === '/api/calibrate') {",
            "    calBodies.push(body);",
            "    return { ok: true, json: async () => ({",
            "      measurements_source: 'cal.json',",
            "    }) };",
            "  }",
            "  if (route === '/api/phase_map') {",
            "    return { ok: true, json: async () => ({",
            "      phase: 'decode', token_grid: [], context_grid: [], cells: [],",
            "    }) };",
            "  }",
            "  return { ok: true, json: async () => (",
            f"    {default_eval_json}",
            "  ) };",
            "};",
        ]
    )
    precal_bytes = list(
        json.dumps(
            {"schema": "advisor.measurements.v1", "source": {"batch": 16}}
        ).encode("utf-8")
    )
    return seed_case, mock_fetch_js, json.dumps(precal_bytes)


def test_workbench_displays_confidence_flags_and_upload_js(tmp_path: Path) -> None:
    """Verify workbench JS renders confidence, warning flags, mesh, and trace tags."""
    js_bin = _require_js_runtime()
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))
    seed_case, mock_fetch_js, precal_json = _build_confidence_flags_js_fixture(seed)
    driver = tmp_path / "js_confidence_flags.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed_case, wb_html, mock_fetch_js=mock_fetch_js),
                advisor.assets.load_workbench_js(),
                "const byId = (id) => document.getElementById(id);",
                "const snap = () => ({",
                "  summary: byId('wb-verdict-summary').innerHTML,",
                "  warn: byId('wb-warn-banner').textContent,",
                "  drawer: byId('wb-deriv-drawer').innerHTML,",
                "  preview: byId('wb-cal-source-preview').textContent,",
                "});",
                "(async () => {",
                "  const first = snap();",
                "  window.wbPinRegime(1, 'A');",
                "  const second = snap();",
                "  window.wbPinRegime(2, 'A');",
                "  const third = snap();",
                "  byId('ctl-tp').value = '2';",
                "  byId('ctl-dp').value = '4';",
                "  byId('ctl-ep').value = '8';",
                "  window.wbOnCalStampChange();",
                "  const meshPreview = byId('wb-cal-source-preview').textContent;",
                "  await window.wbUploadCalibrationFile({",
                "    name: 'raw.xplane.pb',",
                "    arrayBuffer: async () => new Uint8Array([1, 2]).buffer,",
                "  });",
                "  await window.wbUploadCalibrationFile({",
                "    name: 'precal.json',",
                "    arrayBuffer: async () => new Uint8Array(",
                f"      {precal_json}",
                "    ).buffer,",
                "  });",
                "  byId('ctl-cal-stamp-workload').checked = false;",
                "  window.wbOnCalStampChange();",
                "  const offPreview = byId('wb-cal-source-preview').textContent;",
                "  await window.wbUploadCalibrationFile({",
                "    name: 'raw_off.xplane.pb',",
                "    arrayBuffer: async () => new Uint8Array([3, 4]).buffer,",
                "  });",
                "  print(JSON.stringify({",
                "    first, second, third, meshPreview, offPreview, calBodies,",
                "  }));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    out = _expect_dict(json.loads(_run_workbench_js(js_bin, driver)))
    first = _expect_dict(out["first"])
    assert "validated_end_to_end" in str(first["summary"])
    assert "prov-tag-MEASURED" in str(first["summary"])
    assert "hbm_pool_overflow" in str(first["warn"])
    assert "microbatch_rerun" in str(first["warn"])
    assert "workload_measurements_dropped" in str(first["warn"])
    assert "core_limits_pinned" not in str(first["warn"])
    assert "validated_end_to_end" in str(first["drawer"])
    assert "flag-pill" in str(first["drawer"])
    assert "Tag raw trace as:" in str(first["preview"])

    second = _expect_dict(out["second"])
    assert "bounded" in str(second["summary"])
    assert "prov-tag-DERIVED" in str(second["summary"])
    assert "Physical HBM OOM" in str(second["warn"])
    assert "microbatch_rerun" not in str(second["warn"])
    assert "core_limits_pinned" not in str(second["warn"])

    third = _expect_dict(out["third"])
    assert "prior_only" in str(third["summary"])
    assert "prov-tag-ASSUMED" in str(third["summary"])
    assert str(third["warn"]) == ""
    assert "TP2 x DP4 x EP8" in str(out["meshPreview"])
    assert "launch-gap/collective calibration only" in str(out["offPreview"])

    cal_bodies = [_expect_dict(item) for item in _expect_list(out["calBodies"])]
    raw_on, precal_body, raw_off = cal_bodies
    assert raw_on["filename"] == "raw.xplane.pb"
    assert "batch" in raw_on
    assert "tp" in raw_on
    assert raw_on["scope"] == "per_op"
    assert sorted(precal_body.keys()) == ["content_base64", "filename"]
    assert sorted(raw_off.keys()) == ["content_base64", "filename"]


def test_serve_op_overhead_us_nullable_reset_and_read_payload_null(
    tmp_path: Path,
) -> None:
    """Verify server op_overhead_us omit/null reset and JS readPayload null default."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    chip_spec = advisor.resolve_chip_spec("tpu7x")
    custom_gap_us = 5.0
    base_wl = advisor.WorkloadSpec(op_overhead_us=custom_gap_us)
    state = _WorkbenchServerState(profile, chip_spec, base_workload=base_wl)

    adv_req = {"phase": "decode", "batch": 16, "tp": 8, "ep": 8, "dcp": 1}
    _, inherited_resp = _dispatch_post_route(state, "/api/advise", adv_req)
    inherited_rep = _expect_dict(inherited_resp["report"])
    inherited_gap = _expect_dict(
        _expect_dict(inherited_rep["metrics"])["launch_gap_us"]
    )
    assert float(cast("float", inherited_gap["value"])) == pytest.approx(custom_gap_us)

    _, reset_resp = _dispatch_post_route(
        state, "/api/advise", {**adv_req, "op_overhead_us": None}
    )
    reset_rep = _expect_dict(reset_resp["report"])
    reset_gap = _expect_dict(_expect_dict(reset_rep["metrics"])["launch_gap_us"])
    assert float(cast("float", reset_gap["value"])) == pytest.approx(
        advisor.constants.DEFAULT_LAUNCH_GAP_VAL_US
    )
    assert reset_gap["value"] != custom_gap_us

    js_bin = _require_js_runtime()
    sweep = advisor.advise_regimes(profile, chip_spec)
    wb_html = advisor.render_workbench_html(profile, chip_spec, sweep, mode="live")
    match = ADVISOR_DATA_RE.search(wb_html)
    assert match is not None
    seed = _expect_dict(json.loads(match.group(1).replace("<\\/", "</")))
    regimes_list = [_expect_dict(r) for r in _expect_list(seed["regimes"])]
    default_eval = dict(_expect_dict(seed["default_eval"]))
    reg0 = dict(regimes_list[0])
    reg0_wl = dict(_expect_dict(reg0["workload"]))
    reg0_wl.pop("op_overhead_us", None)
    reg0["workload"] = reg0_wl
    reg1 = dict(regimes_list[1])
    reg1_wl = dict(_expect_dict(reg1["workload"]))
    explicit_gap_us = 3.5
    reg1_wl["op_overhead_us"] = explicit_gap_us
    reg1["workload"] = reg1_wl
    reg2 = dict(regimes_list[2])
    reg2_wl = dict(_expect_dict(reg2["workload"]))
    reg2_wl["op_overhead_us"] = 0.0
    reg2["workload"] = reg2_wl
    regimes_list[0], regimes_list[1], regimes_list[2] = reg0, reg1, reg2
    seed["regimes"] = regimes_list
    seed["default_eval"] = default_eval

    default_eval_json = json.dumps(default_eval)
    mock_fetch_js = "\n".join(
        [
            "const adviseBodies = [];",
            "var fetch = async (route, opts) => {",
            "  const body = opts && opts.body ? JSON.parse(opts.body) : {};",
            "  if (route === '/api/advise') adviseBodies.push(body);",
            f"  return {{ ok: true, json: async () => ({default_eval_json}) }};",
            "};",
        ]
    )
    driver = tmp_path / "gjs_read_payload_op_overhead.js"
    driver.write_text(
        "\n".join(
            [
                *_browser_dom_preamble(seed, wb_html, mock_fetch_js=mock_fetch_js),
                advisor.assets.load_workbench_js(),
                "(async () => {",
                "  window.wbPinRegime(0, 'A');",
                "  window.wbSetDispatchRegime('auto');",
                "  window.wbPinRegime(1, 'A');",
                "  window.wbSetDispatchRegime('auto');",
                "  window.wbPinRegime(2, 'A');",
                "  window.wbSetDispatchRegime('auto');",
                "  print(JSON.stringify(adviseBodies.map((b) => b.op_overhead_us)));",
                "})().catch((err) => { print('ERR:' + err); });",
            ]
        ),
        encoding="utf-8",
    )
    posted_gaps = _expect_list(json.loads(_run_workbench_js(js_bin, driver)))
    assert len(posted_gaps) == CONFIDENCE_REGIME_COUNT
    assert posted_gaps[0] is None
    assert posted_gaps[1] == pytest.approx(explicit_gap_us)
    assert posted_gaps[2] == 0.0


# --- Phase 3 Functional Tests ---

HTTP_BAD_REQUEST = 400
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNSUPPORTED_MEDIA = 415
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

SCOPE_LIST: tuple[str, ...] = ("per_op", "single_layer", "layer_group", "whole_step")

SCOPE_LIST: tuple[str, ...] = ("per_op", "single_layer", "layer_group", "whole_step")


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
    mixed_ref = regimes.sweep_reference_workload(q_sw, phase="mixed")
    assert mixed_ref.spec_tokens == 0
    mixed_pmap = regimes.build_phase_map_payload(
        q_prof, q_chip, q_sw, options=regimes.PhaseMapOptions(phase="mixed")
    )
    mixed_cells = [expect_dict(c) for c in expect_list(mixed_pmap["cells"])]
    assert mixed_cells
    assert all(int(cast("int", c["spec_tokens"])) == 0 for c in mixed_cells)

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


def test_workbench_seed_control_schema_and_phase_policies(
    qwen_bundle: BundleT,
) -> None:
    """Verify JS/CSS tokens, `control_schema`, and `PHASE_POLICIES` invariants."""
    _prof, _chip, _sw, _live_html, seed = qwen_bundle
    js_src = assets.load_workbench_js()
    css_src = assets.load_workbench_css()
    assert "DATA.control_schema" in js_src
    assert "DATA.default_kv_page_size" in js_src
    assert ".wb-pill-kpi" in css_src

    assert seed["default_kv_page_size"] == constants.TURBOQUANT_DEFAULT_PAGE_SIZE
    ctrl_schema = expect_dict(seed["control_schema"])
    assert {"fields", "pinned_fields"} <= set(ctrl_schema)
    assert "control_ids" not in ctrl_schema
    assert "nullable_reset_fields" not in ctrl_schema
    assert not hasattr(specs, "WORKLOAD_CONTROL_IDS")
    assert set(workbench.PHASE_POLICIES) == set(workbench.WORKBENCH_PHASE_DEFAULTS)


def test_phase_map_cells_include_effective_context(qwen_bundle: BundleT) -> None:
    """Verify every `build_phase_map_payload` cell reports `effective_context`."""
    prof, chip, sw, _, _ = qwen_bundle
    cmap = regimes.build_phase_map_payload(
        prof, chip, sw, options=regimes.PhaseMapOptions(phase="decode")
    )
    cells = expect_list(cmap["cells"])
    assert cells
    assert all("effective_context" in expect_dict(cell) for cell in cells)


def test_workbench_workload_parsing_and_phase_layout_resolution(
    monkeypatch: pytest.MonkeyPatch, qwen_bundle: BundleT
) -> None:
    """Verify host-table override canonicalization, `effective_context`, and layouts."""
    _prof, chip, sw, _, _ = qwen_bundle
    with pytest.raises(errors.MegakernelConfigError):
        specs.workload_spec_from_serialized(cast("Mapping[str, object]", [1]))
    parsed = specs.workload_spec_from_mapping(
        {"phase": "decode", "op_overhead_us": None}
    )
    assert parsed.op_overhead_us is None
    ser_ov = specs.workload_spec_from_serialized(
        {"phase": "decode", "host_table_hbm_overrides": [["b", False], ["a", True]]}
    )
    assert ser_ov.host_table_hbm_overrides == (("b", False), ("a", True))
    assert ser_ov.effective_host_table_hbm_overrides == (("a", True), ("b", False))

    pcp_base = make_workload("prefill", tp=TP_4, ep=TP_8, dp=TP_2, pcp=PCP_2)
    pcp_map = regimes.build_phase_map_payload(
        _prof,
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
        _prof,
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


def test_serve_allowlists_and_calibrated_source_label(
    tmp_path: Path, kimi_bundle: BundleT
) -> None:
    """Verify `STARTUP_SWEPT_FIELDS` Phase-3 keys and `calibrated_source_label`."""
    assert set(serve.STARTUP_SWEPT_FIELDS) < set(specs.ALLOWED_WORKLOAD_MAPPING_KEYS)
    assert {"execution", "host_table_hbm_overrides", "layout_execution"} <= set(
        serve.STARTUP_SWEPT_FIELDS
    )
    _k_prof, k_chip, _, _, _ = kimi_bundle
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


def test_serve_calibrate_nan_rollback_preserves_calibrated_snap() -> None:
    """Verify NaN calibration commit rollback preserves non-None calibrated snapshot."""
    prof = advisor.resolve_model_profile(QWEN)
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    state = _WorkbenchServerState(prof, chip)
    _dispatch_post_route(
        state,
        "/api/calibrate",
        {"filename": "seed.xplane.pb", "content_base64": _xplane_b64()},
    )
    before_snap = state.snapshot()
    assert before_snap[0] is not None
    with pytest.raises(ValueError, match="nan"):
        state.commit_calibration(None, {"bad": float("nan")})
    assert state.snapshot() == before_snap


def test_serve_cli_execution_and_host_table_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `serve` parser `--execution` and `--host-table-hbm` flags."""
    srv_parser = cli.build_serve_arg_parser()
    srv_help = " ".join(srv_parser.format_help().partition("\noptions:\n")[2].split())
    assert "--execution {full,ced}" in srv_help
    assert "--host-table-hbm HOST_TABLE_HBM" in srv_help
    parsed_srv = srv_parser.parse_args(
        ["--execution", "ced", "--host-table-hbm", "engram_l1=true"]
    )
    assert parsed_srv.execution == "ced"
    assert parsed_srv.host_table_hbm == ["engram_l1=true"]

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


def test_workbench_html_stage_phase_hidden_and_clear_override(
    qwen_bundle: BundleT,
) -> None:
    """Verify #wb-stage-phase hides cleanly at load and empty () clear is preserved."""
    _prof, _chip, sweep, html, _seed = qwen_bundle
    match = re.search(r'<div id="wb-stage-phase"[^>]*style="([^"]+)"', html)
    assert match is not None
    style = match.group(1)
    assert style.count("display:") == 1
    assert style.startswith("display:none;")

    un_dec = dataclasses.replace(
        sweep.parallelism, host_table_hbm_overrides=(("ple", True),)
    )
    cleared_par = dataclasses.replace(sweep.parallelism, host_table_hbm_overrides=())
    cleared_sweep = dataclasses.replace(
        sweep,
        parallelism=cleared_par,
        prefill_parallelism=None,
        regimes=(),
        base_host_table_hbm_overrides=None,
    )
    _, t_map = workbench._extract_explicit_base_overrides(cleared_sweep, un_dec, un_dec)
    assert t_map == {}


def test_workbench_phase_cell_and_swap_preserves_saturation_layout(
    tmp_path: Path, qwen_bundle: BundleT
) -> None:
    """Verify saturation layout survives cell click/swap and SVG legend fits."""
    require_js_runtime()
    _prof, _chip, _sweep, html, seed = qwen_bundle
    meta = extract_html_dom_metadata(html)
    base_eval = expect_dict(seed["default_eval"])

    sat_seed = json.loads(json.dumps(seed))
    sat_seed["mode"] = "live"
    sat_seed["phase_layouts"] = {
        "decode": {
            "tp": 8,
            "ep": 8,
            "dp": 1,
            "pp": 1,
            "dcp": 1,
            "pcp": 1,
            "execution": "full",
            "host_table_hbm_overrides": {"ple": True},
        },
        "prefill": {
            "tp": 8,
            "ep": 8,
            "dp": 1,
            "pp": 1,
            "dcp": 1,
            "pcp": 1,
            "execution": "full",
            "host_table_hbm_overrides": {"ple": False},
        },
    }
    sat_reg = json.loads(json.dumps(sat_seed["regimes"][0]))
    sat_reg["workload"].update(
        {
            "phase": "decode",
            "tp": 4,
            "ep": 4,
            "dp": 2,
            "pp": 1,
            "dcp": 1,
            "pcp": 1,
            "execution": None,
            "layout_execution": "ced",
            "host_table_hbm_overrides": None,
            "layout_host_table_hbm_overrides": {"ple": False},
        }
    )
    dec_reg = json.loads(json.dumps(sat_seed["regimes"][0]))
    dec_reg["workload"].update(
        {
            "phase": "decode",
            "tp": 8,
            "ep": 8,
            "dp": 1,
            "execution": None,
            "layout_execution": "full",
            "host_table_hbm_overrides": None,
            "layout_host_table_hbm_overrides": {"ple": True},
        }
    )
    sat_seed["regimes"] = [sat_reg, dec_reg]
    sat_seed["regime_evals"] = [base_eval, base_eval]
    sat_pm = {
        "phase": "decode",
        "token_grid": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "context_grid": [1024, 4096],
        "cells": [
            {
                "tokens": 8,
                "context": 1024,
                "batch": 16,
                "isl": 1024,
                "effective_context": 1024,
                "chunk_size": 0,
                "spec_tokens": 0,
                "recommended_scope": "whole_step",
                "core_ready_scope": "per_op",
                "hbm_fits": True,
                "valid": True,
            }
        ],
    }
    pre_pm = {
        "phase": "prefill",
        "token_grid": [128, 256, 512, 1024, 2048, 4096],
        "context_grid": [1024],
        "cells": [],
    }
    pin_seed = json.loads(json.dumps(seed))
    pin_seed["mode"] = "live"
    pin_seed["regimes"][0]["workload"].update(
        {
            "phase": "prefill",
            "prefix_hit_rate": 0.5,
            "microbatches": 2,
            "vmem_fit_headroom": True,
        }
    )

    cases = [
        {
            "name": "sat_phase_cell_and_double_swap",
            "seed": sat_seed,
            "domMeta": meta,
            "routes": {"/api/advise": base_eval, "/api/phase_map": sat_pm},
            "code": """
                window.wbPinRegime(0, 'A');
                window.wbSetStageTab('phase');
                for (let i = 0; i < 8; i += 1) await Promise.resolve();
                window.wbSelectPhaseCell(8, 1024);
                const lblCell = byId('lbl-execution').textContent;
                const ctlCell = byId('ctl-execution').value;
                const advCell = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                window.wbPinRegime(0, 'A');
                byId('ctl-batch').value = '32';
                window.wbOnControl();
                await Promise.resolve();
                window.wbPinRegime(1, 'B');
                window.wbSwapAB();
                window.wbSwapAB();
                const lblSwap = byId('lbl-execution').textContent;
                const ctlSwap = byId('ctl-execution').value;
                return {
                  lblCell, ctlCell, execCell: advCell.execution, lblSwap, ctlSwap,
                };
            """,
        },
        {
            "name": "pinned_fields_control_vs_phase_change",
            "seed": pin_seed,
            "domMeta": meta,
            "routes": {"/api/advise": base_eval, "/api/phase_map": pre_pm},
            "code": """
                window.wbPinRegime(0, 'A');
                byId('ctl-batch').value = '4';
                window.wbOnControl();
                const keepBody = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                byId('ctl-phase').value = 'decode';
                window.wbOnPhaseChange();
                const resetBody = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                return { keepBody, resetBody };
            """,
        },
        {
            "name": "phase_map_legend_fits_viewbox",
            "seed": sat_seed,
            "domMeta": meta,
            "routes": {"/api/advise": base_eval, "/api/phase_map": pre_pm},
            "code": """
                window.wbSetPhaseMapMode('core_ready');
                window.wbSetStageTab('phase');
                for (let i = 0; i < 8; i += 1) await Promise.resolve();
                const svgPre = byId('wb-phase-map-svg').innerHTML;
                return { svgPre };
            """,
        },
        {
            "name": "phase_map_decode_legend_fits",
            "seed": sat_seed,
            "domMeta": meta,
            "routes": {"/api/advise": base_eval, "/api/phase_map": sat_pm},
            "code": """
                window.wbSetStageTab('phase');
                for (let i = 0; i < 8; i += 1) await Promise.resolve();
                return { svgDec: byId('wb-phase-map-svg').innerHTML };
            """,
        },
    ]
    out = run_workbench_js_batch(tmp_path, cases)

    sat_res = expect_dict(out["sat_phase_cell_and_double_swap"])
    assert (sat_res["lblCell"], sat_res["ctlCell"], sat_res["execCell"]) == (
        "ced",
        "ced",
        None,
    )
    assert (sat_res["lblSwap"], sat_res["ctlSwap"]) == ("ced", "ced")

    pin_res = expect_dict(out["pinned_fields_control_vs_phase_change"])
    keep_b = expect_dict(pin_res["keepBody"])
    reset_b = expect_dict(pin_res["resetBody"])
    assert (
        keep_b["prefix_hit_rate"],
        keep_b["microbatches"],
        keep_b["vmem_fit_headroom"],
    ) == (0.5, 2, True)
    assert (
        reset_b["prefix_hit_rate"],
        reset_b["microbatches"],
        reset_b["vmem_fit_headroom"],
    ) == (0, 0, True)

    for leg_svg in (
        str(expect_dict(out["phase_map_legend_fits_viewbox"])["svgPre"]),
        str(expect_dict(out["phase_map_decode_legend_fits"])["svgDec"]),
    ):
        vb_m = re.search(r'viewBox="0 0 (\d+) (\d+)"', leg_svg)
        assert vb_m is not None
        vb_w = int(vb_m.group(1))
        legend_texts = re.findall(
            r'<text x="(\d+)" y="(?:14|27)"[^>]*>([^<]+)</text>', leg_svg
        )
        assert len(legend_texts) == 2
        for x_str, txt in legend_texts:
            assert int(x_str) + len(txt) * 10 * 0.62 <= vb_w


def test_workbench_saturation_host_table_survives_cell_and_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify host-table saturation overrides survive cell click and A/B double swap."""
    require_js_runtime()
    chip = advisor.resolve_chip_spec(CHIP_TPU7X)
    ple_prof, _ = _make_ple_csa_profile(monkeypatch, "js-sat-ple-prof", tables=("ple",))
    ple_sw = advisor.advise_regimes(ple_prof, chip)
    ple_html = workbench.render_workbench_html(ple_prof, chip, ple_sw, mode="live")
    ple_seed, ple_meta = (
        extract_workbench_seed(ple_html),
        extract_html_dom_metadata(ple_html),
    )
    base_eval = expect_dict(ple_seed["default_eval"])
    sat_seed = json.loads(json.dumps(ple_seed))
    sat_seed["mode"] = "live"
    sat_seed["phase_layouts"]["decode"]["host_table_hbm_overrides"] = {"ple": True}
    sat_seed["phase_layouts"]["prefill"]["host_table_hbm_overrides"] = {"ple": False}
    sat_reg = json.loads(json.dumps(sat_seed["regimes"][0]))
    sat_reg["workload"].update(
        {
            "phase": "decode",
            "tp": 4,
            "ep": 4,
            "dp": 2,
            "pp": 1,
            "dcp": 1,
            "pcp": 1,
            "host_table_hbm_overrides": None,
            "layout_host_table_hbm_overrides": {"ple": False},
        }
    )
    sat_seed["regimes"] = [sat_reg, sat_seed["regimes"][1]]
    sat_pm = {
        "phase": "decode",
        "mesh": {"tp": 4, "ep": 4, "dp": 2, "pp": 1, "dcp": 1, "pcp": 1},
        "token_grid": [8],
        "context_grid": [1024],
        "cells": [
            {
                "tokens": 8,
                "context": 1024,
                "batch": 16,
                "isl": 1024,
                "effective_context": 1024,
                "chunk_size": 0,
                "spec_tokens": 0,
                "recommended_scope": "whole_step",
                "core_ready_scope": "per_op",
                "hbm_fits": True,
                "valid": True,
            }
        ],
    }
    cases = [
        {
            "name": "sat_host_table_cell_and_swap",
            "seed": sat_seed,
            "domMeta": ple_meta,
            "routes": {"/api/advise": base_eval, "/api/phase_map": sat_pm},
            "code": """
                const readLbl = () => {
                  const nodes =
                    document.querySelectorAll('[data-host-table-lbl]') || [];
                  const node = nodes.find(
                    (n) => n && n.dataset && n.dataset.hostTableLbl === 'ple'
                  );
                  return node ? node.textContent : null;
                };
                window.wbPinRegime(0, 'A');
                window.wbSetStageTab('phase');
                for (let i = 0; i < 8; i += 1) await Promise.resolve();
                window.wbSelectPhaseCell(8, 1024);
                const ctlCell = byId('ctl-host-table-ple').value;
                const lblCell = readLbl();
                const advCell = state.requests.filter(
                  (r) => r.route === '/api/advise'
                ).slice(-1)[0].body;
                window.wbPinRegime(0, 'A');
                byId('ctl-batch').value = '32';
                window.wbOnControl();
                await Promise.resolve();
                window.wbPinRegime(1, 'B');
                window.wbSwapAB();
                window.wbSwapAB();
                const ctlSwap = byId('ctl-host-table-ple').value;
                const lblSwap = readLbl();
                return {
                  ctlCell, lblCell, ovCell: advCell.host_table_hbm_overrides,
                  ctlSwap, lblSwap,
                };
            """,
        }
    ]
    res = expect_dict(
        run_workbench_js_batch(tmp_path, cases)["sat_host_table_cell_and_swap"]
    )
    assert (res["ctlCell"], res["lblCell"], res["ovCell"]) == ("false", "cpu", None)
    assert (res["ctlSwap"], res["lblSwap"]) == ("false", "cpu")

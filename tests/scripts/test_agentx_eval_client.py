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
"""Tests for agentx_eval_client.sh remote URLs, forwarder, and normalization."""

from __future__ import annotations

import gzip
import http.client
import http.server
import importlib.util
import json
import os
import pathlib
import socket
import stat
import subprocess
import sys
import threading
from typing import Any

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_AGENTX_EVAL_CLIENT = (
    _REPO_ROOT
    / "scripts"
    / "vllm"
    / "benchmark"
    / "inferencex"
    / "agentx_eval_client.sh"
)
_FORWARDER_SCRIPT = (
    _REPO_ROOT
    / "scripts"
    / "vllm"
    / "benchmark"
    / "inferencex"
    / "loopback_forwarder.py"
)
_CHECK_REG_SCRIPT = (
    _REPO_ROOT / "scripts" / "vllm" / "benchmarking" / "check_regression.py"
)
_TOPOLOGY_ENV = {
    "IS_MULTINODE": "true",
    "DISAGG": "false",
    "PREFILL_TP": "8",
    "PREFILL_EP": "32",
    "PREFILL_DP_ATTN": "true",
    "PREFILL_NUM_WORKERS": "4",
    "DECODE_TP": "0",
    "DECODE_EP": "0",
    "DECODE_DP_ATTN": "false",
    "DECODE_NUM_WORKERS": "0",
}
# The labels every run needs; InferenceX files and gates the row by them.
_REQUIRED_ARGS = (
    "--eval-conc",
    "16",
    "--chips",
    "32",
    "--model-prefix",
    "kimik3",
    "--precision",
    "fp8",
)


def _install_fast_sleep(fake_bin: pathlib.Path) -> None:
    """Stub sleep so wait_server_idle drains quickly instead of sleeping 20s."""
    sleep_stub = fake_bin / "sleep"
    sleep_stub.write_text("#!/bin/bash\nexec /bin/sleep 0.05\n")
    sleep_stub.chmod(sleep_stub.stat().st_mode | stat.S_IXUSR)


def _load_module(name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev
    return mod


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _MockDisaggEndpoint:
    """Local HTTP endpoint serving health, metrics, models, and chat completions."""

    def __init__(
        self,
        prefix: str = "",
        model_id: str = "moonshotai/Kimi-K3",
        *,
        model_ids: list[str] | None = None,
        include_max_model_len: bool = True,
        required_api_key: str | None = None,
        models_raw_body: bytes | None = None,
        serve_metrics: bool = True,
        fail_models_if_exists: pathlib.Path | None = None,
    ):
        self.prefix = prefix
        self.model_ids = model_ids if model_ids is not None else [model_id]
        self.include_max_model_len = include_max_model_len
        self.required_api_key = required_api_key
        self.models_raw_body = models_raw_body
        self.serve_metrics = serve_metrics
        self.fail_models_if_exists = fail_models_if_exists
        self.requests: list[tuple[str, str]] = []
        self.seen_auth_headers: list[str | None] = []
        endpoint = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _check_auth(self) -> bool:
                endpoint.seen_auth_headers.append(self.headers.get("Authorization"))
                key = endpoint.required_api_key
                if key is None or self.headers.get("Authorization") == f"Bearer {key}":
                    return True
                self._send(401, b'{"error":"unauthorized"}', "application/json")
                return False

            def do_GET(self) -> None:
                endpoint.requests.append(("GET", self.path))
                if not self._check_auth():
                    return
                if self.path in (
                    f"{endpoint.prefix}/health",
                    "/health",
                    "/healthcheck",
                ):
                    self._send(200, b'{"status":"ok"}', "application/json")
                elif endpoint.serve_metrics and self.path in (
                    f"{endpoint.prefix}/metrics",
                    "/metrics",
                ):
                    self._send(
                        200,
                        b'vllm:cache_config_info{block_size="1296"} 1\n'
                        b"vllm:num_requests_running 0\n"
                        b"vllm:num_requests_waiting 0\n",
                        "text/plain",
                    )
                elif self.path == f"{endpoint.prefix}/v1/models":
                    if (
                        endpoint.fail_models_if_exists is not None
                        and endpoint.fail_models_if_exists.exists()
                    ):
                        self._send(503, b'{"error":"server down"}', "application/json")
                        return
                    if endpoint.models_raw_body is not None:
                        self._send(200, endpoint.models_raw_body, "application/json")
                        return
                    entries = []
                    for mid in endpoint.model_ids:
                        entry: dict[str, Any] = {"id": mid}
                        if endpoint.include_max_model_len:
                            entry["max_model_len"] = 65536
                        entries.append(entry)
                    card = {"data": entries}
                    self._send(
                        200, json.dumps(card).encode("utf-8"), "application/json"
                    )
                else:
                    self._send(404, b"{}", "application/json")

            def do_POST(self) -> None:
                endpoint.requests.append(("POST", self.path))
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if not self._check_auth():
                    return
                payload = json.loads(raw.decode("utf-8") or "{}")
                if self.path == f"{endpoint.prefix}/v1/chat/completions":
                    if payload.get("stream"):
                        self.close_connection = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        chunk = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    reply = {
                        "choices": [
                            {"message": {"content": "ok"}, "finish_reason": "stop"}
                        ]
                    }
                    self._send(
                        200, json.dumps(reply).encode("utf-8"), "application/json"
                    )
                else:
                    self._send(404, b"{}", "application/json")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}{prefix}"
        threading.Thread(
            target=self._server.serve_forever, args=(0.05,), daemon=True
        ).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def make_endpoint():
    endpoints: list[_MockDisaggEndpoint] = []

    def _make(*args: Any, **kwargs: Any) -> _MockDisaggEndpoint:
        ep = _MockDisaggEndpoint(*args, **kwargs)
        endpoints.append(ep)
        return ep

    yield _make
    for ep in endpoints:
        ep.close()


@pytest.fixture
def make_forwarder():
    mod = _load_module("loopback_forwarder_test", _FORWARDER_SCRIPT)
    servers: list[http.server.ThreadingHTTPServer] = []

    def _make(
        upstream: str, *, timeout: float = 5.0, api_key: str | None = None
    ) -> tuple[str, int]:
        srv = mod.create_server(upstream, timeout=timeout, api_key=api_key)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        return "127.0.0.1", int(srv.server_address[1])

    yield _make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def _make_fake_inferencex(root: pathlib.Path) -> pathlib.Path:
    """Create a minimal InferenceX tree for agentx_eval_client.sh unit tests."""
    ix = root / "InferenceX"
    (ix / "utils" / "aiperf" / "src").mkdir(parents=True)
    (ix / "benchmarks").mkdir(parents=True)
    (ix / "infx" / "evals").mkdir(parents=True)
    (ix / "benchmarks" / "runtime_settings.sh").write_text("#!/bin/bash\n")
    (ix / "infx" / "evals" / "thresholds.yaml").write_text("kimik3: {}\n")
    (ix / "infx" / "evals" / "validate_scores.py").write_text(
        "import sys\nprint('PASS: stub validate_scores')\nsys.exit(0)\n"
    )
    (ix / "benchmarks" / "benchmark_lib.sh").write_text(
        """#!/bin/bash
run_eval() {
    local port=""
    while [[ $# -gt 0 ]]; do
        case $1 in
            --port) port="$2"; shift 2 ;;
            *) shift ;;
        esac
    done
    # Verify that 127.0.0.1:$port answers /v1/models (tests the local forwarder
    # when --server-url points to a prefixed or remote endpoint).
    curl -sf --max-time 10 -H "Authorization: Bearer EMPTY" \
        "http://127.0.0.1:${port}/v1/models" >/dev/null || return 1
    mkdir -p "${EVAL_RESULT_DIR:-.}"
    if [[ "${EVAL_FRAMEWORK:-}" == "kimi-vendor" ]]; then
        local sse
        sse=$(curl -sfN --max-time 10 -H "Content-Type: application/json" \
            -H "Authorization: Bearer EMPTY" \
            -d '{"model":"m","messages":[],"stream":true}' \
            "http://127.0.0.1:${port}/v1/chat/completions") || return 1
        [[ "$sse" == *"[DONE]"* ]] || return 1
        cat > "${EVAL_RESULT_DIR:-.}/results_kimi_vendor_20260401_120000.json" << JSON
{
  "results": {
    "${EVAL_SUITE}": {
      "exact_match,strict-match": 0.965,
      "exact_match_stderr,strict-match": 0.0
    }
  }
}
JSON
    else
        cat > "${EVAL_RESULT_DIR:-.}/results_gsm8k.json" << 'JSON'
{
  "results": {
    "gsm8k": {
      "exact_match,flexible-extract": 0.92,
      "exact_match_stderr,flexible-extract": 0.01
    }
  }
}
JSON
    fi
}
"""
    )
    return ix


def _write_run_eval_stub(ix: pathlib.Path, payload: Any, rc: int = 0) -> None:
    """Make the fake run_eval write ``payload`` as its results JSON and return ``rc``.

    ``payload=None`` writes no results file.
    """
    body = ""
    if payload is not None:
        body = (
            '    mkdir -p "$EVAL_RESULT_DIR"\n'
            f"    cat > \"$EVAL_RESULT_DIR/results_stub.json\" << 'JSON'\n"
            f"{json.dumps(payload)}\nJSON\n"
        )
    (ix / "benchmarks" / "benchmark_lib.sh").write_text(
        f"#!/bin/bash\nrun_eval() {{\n{body}    return {rc}\n}}\n"
    )


def _client_env(tmp_path: pathlib.Path, **extra: str) -> tuple[pathlib.Path, dict]:
    """Return a fake InferenceX checkout and the environment a full run needs."""
    scratch = tmp_path / "scratch"
    ix = _make_fake_inferencex(scratch)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fast_sleep(fake_bin)
    env = {
        **_TOPOLOGY_ENV,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "AGENTX_SCRATCH_DIR": str(scratch),
        **extra,
    }
    return ix, env


def _run_client(
    args: list[str], env: dict | None = None, timeout: float = 30
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(_AGENTX_EVAL_CLIENT), *args],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _output(proc: subprocess.CompletedProcess) -> str:
    return f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_agentx_eval_client_remote_url_and_schema_normalization(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(prefix="/gw", model_id="moonshotai/Kimi-K3")
    _, env = _client_env(tmp_path)
    results_dir = tmp_path / "eval_results"

    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema_full",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    # The fake run_eval streamed through the forwarder to the prefixed endpoint.
    assert ("POST", "/gw/v1/chat/completions") in endpoint.requests

    # kimi_vendor_eval.py's exact_match,strict-match (hyphen) is copied to
    # acc,none in gate/results_<suite>.json so check_regression.load_eval_results
    # reads only normalized files without racing raw per-suite outputs. Its
    # constant 0.0 stderr is not copied: it is not a measurement.
    gate_dir = results_dir / "gate"
    gate_file = gate_dir / "results_kimi_tool_call_schema_full.json"
    assert not (results_dir / "results_kimi_tool_call_schema_full.json").exists()
    schema_res = json.loads(gate_file.read_text())
    assert schema_res["results"]["kimi_tool_call_schema_full"] == {
        "exact_match,strict-match": 0.965,
        "exact_match_stderr,strict-match": 0.0,
        "acc,none": 0.965,
    }

    # Even if a copy (e.g. downloaded from GCS) gives the raw vendor file a
    # newer mtime than the normalized file, gating on results_dir/gate keeps
    # the normalized acc,none entry.
    raw_files = list(
        (results_dir / "kimi_tool_call_schema_full").rglob("results_kimi_vendor_*.json")
    )
    assert len(raw_files) == 1
    newer_mtime = gate_file.stat().st_mtime + 3600
    os.utime(raw_files[0], (newer_mtime, newer_mtime))

    check_reg = _load_module("check_reg_r2", _CHECK_REG_SCRIPT)
    loaded = check_reg.load_eval_results(gate_dir)
    assert loaded["kimi_tool_call_schema_full"] == {"acc,none": 0.965}
    gate = check_reg.check_eval(
        loaded,
        {"kimi_tool_call_schema_full": {"acc,none": 0.95, "acc_stderr,none": 0.0}},
        tolerance=0.015,
    )
    assert gate.failed_count == 0


def test_agentx_eval_client_drains_between_suites_on_endpoint_without_metrics(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(serve_metrics=False)
    _, env = _client_env(tmp_path)
    results_dir = tmp_path / "no_metrics_results"

    # A /metrics 404 has to read as drained. Read as unreachable, the drain
    # between the suites waits out its 1800 s timeout and this times out.
    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
        timeout=20,
    )
    assert proc.returncode == 0, _output(proc)
    assert ("GET", "/metrics") in endpoint.requests
    assert "did not drain" not in proc.stdout
    assert (results_dir / "gate" / "results_gsm8k.json").exists()
    assert (results_dir / "gate" / "results_kimi_tool_call_schema.json").exists()


@pytest.mark.parametrize("suite", ["bogus", "mmlu_pro"])
def test_agentx_eval_client_rejects_unknown_suite(suite):
    proc = _run_client(["--suites", suite, *_REQUIRED_ARGS])
    assert proc.returncode == 2
    assert f"unknown suite '{suite}'" in proc.stderr


@pytest.mark.parametrize(
    ("dropped", "message"),
    [
        ("--eval-conc", "--eval-conc N is required"),
        ("--chips", "--chips N is required"),
        ("--model-prefix", "--model-prefix NAME is required"),
        ("--precision", "--precision LABEL is required"),
    ],
)
def test_agentx_eval_client_requires_each_row_label(dropped, message):
    i = _REQUIRED_ARGS.index(dropped)
    args = [*_REQUIRED_ARGS[:i], *_REQUIRED_ARGS[i + 2 :]]
    proc = _run_client(
        ["--suites", "gsm8k", *args], {**_TOPOLOGY_ENV, "PATH": "/usr/bin:/bin"}
    )
    assert proc.returncode == 2
    assert message in proc.stderr


def test_agentx_eval_client_requires_topology():
    proc = _run_client(
        ["--suites", "kimi_tool_call_schema", *_REQUIRED_ARGS],
        {"PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 2
    assert "IS_MULTINODE is unset" in proc.stdout


@pytest.mark.parametrize(
    ("bad_url", "must_appear", "must_not_appear"),
    [
        ("ftp://bad.url", "ftp://bad.url", None),
        ("http://bad.url:notaport", "http://bad.url:notaport", None),
        ("http://user:secretpw@bad.url", "<redacted: contains '@'>", "secretpw"),
        ("http://bad.url?q=1", "http://bad.url?q=1", None),
        ("http://bad.url/v1/chat/completions", "/v1/chat/completions", None),
    ],
)
def test_agentx_eval_client_invalid_server_url_uses_shared_rules(
    bad_url, must_appear, must_not_appear
):
    proc = _run_client(["--suites", "gsm8k", *_REQUIRED_ARGS, "--server-url", bad_url])
    assert proc.returncode == 2
    assert must_appear in proc.stderr
    if must_not_appear is not None:
        assert must_not_appear not in proc.stderr


@pytest.mark.parametrize(
    ("rc", "error"),
    [
        pytest.param(1, None, id="eval_fail"),
        pytest.param(0, "No results*.json found for gsm8k", id="no_results_json"),
    ],
)
def test_agentx_eval_client_fails_and_removes_stale_results_json(
    tmp_path, make_endpoint, rc, error
):
    endpoint = make_endpoint()
    ix, env = _client_env(tmp_path)
    _write_run_eval_stub(ix, None, rc=rc)
    results_dir = tmp_path / "eval_results_stale"
    (results_dir / "gate").mkdir(parents=True)
    stale_gate_file = results_dir / "gate" / "results_gsm8k.json"
    stale_legacy_file = results_dir / "results_gsm8k.json"
    stale_payload = json.dumps(
        {"results": {"gsm8k": {"exact_match,strict-match": 0.99, "acc,none": 0.99}}}
    )
    stale_gate_file.write_text(stale_payload)
    stale_legacy_file.write_text(stale_payload)

    proc = _run_client(
        [
            "--suites",
            "gsm8k",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 1
    assert not stale_gate_file.exists()
    assert not stale_legacy_file.exists()
    summary = (results_dir / "summary.md").read_text()
    assert "### gsm8k: FAIL (eval rc=1, validate rc=0)" in summary
    if error is not None:
        assert error in proc.stderr


def _seed_stale_suite(results_dir: pathlib.Path, suite: str) -> None:
    """Populate stale gate, legacy, and raw per-suite files for ``suite``."""
    payload = json.dumps({"results": {suite: {"acc,none": 0.99}}})
    (results_dir / "gate").mkdir(parents=True, exist_ok=True)
    (results_dir / "gate" / f"results_{suite}.json").write_text(payload)
    (results_dir / f"results_{suite}.json").write_text(payload)
    raw_dir = results_dir / suite / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"results_{suite}.json").write_text(payload)


@pytest.mark.parametrize("failure_mode", ["checkout_fail", "server_unreachable"])
def test_agentx_eval_client_clears_stale_results_before_early_exit(
    tmp_path, make_endpoint, failure_mode
):
    results_dir = tmp_path / f"early_stale_{failure_mode}"
    _seed_stale_suite(results_dir, "gsm8k")
    _seed_stale_suite(results_dir, "kimi_tool_call_schema")
    _seed_stale_suite(results_dir, "kimi_tool_call_schema_full")

    extra_args: list[str] = []
    if failure_mode == "checkout_fail":
        endpoint = make_endpoint()
        server_url = endpoint.url
        env = {
            **_TOPOLOGY_ENV,
            "PATH": "/usr/bin:/bin",
            "AGENTX_SCRATCH_DIR": str(tmp_path / "empty_scratch"),
        }
        # Abbreviated commit ref fails inside ix_checkout before the suite loop.
        extra_args = ["--ix-ref", "deadbeef"]
        expected_rc = 2
    else:
        server_url = f"http://127.0.0.1:{_free_port()}"
        _, env = _client_env(tmp_path)
        expected_rc = 1

    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema",
            "--server-url",
            server_url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
            *extra_args,
        ],
        env,
    )
    assert proc.returncode == expected_rc, _output(proc)
    for cleared in ("gsm8k", "kimi_tool_call_schema"):
        assert not (results_dir / "gate" / f"results_{cleared}.json").exists()
        assert not (results_dir / f"results_{cleared}.json").exists()
        assert not (results_dir / cleared).exists()
    # Unlisted suites stay untouched.
    assert (results_dir / "gate" / "results_kimi_tool_call_schema_full.json").exists()


def test_agentx_eval_client_clears_stale_later_suites_when_server_dies_mid_loop(
    tmp_path, make_endpoint
):
    kill_marker = tmp_path / "kill_server"
    endpoint = make_endpoint(fail_models_if_exists=kill_marker)
    ix, env = _client_env(tmp_path)
    (ix / "benchmarks" / "benchmark_lib.sh").write_text(
        f"""#!/bin/bash
run_eval() {{
    mkdir -p "$EVAL_RESULT_DIR"
    cat > "$EVAL_RESULT_DIR/results_gsm8k.json" << 'JSON'
{{
  "results": {{
    "gsm8k": {{
      "exact_match,flexible-extract": 0.92,
      "exact_match_stderr,flexible-extract": 0.01
    }}
  }}
}}
JSON
    touch "{kill_marker}"
}}
"""
    )
    results_dir = tmp_path / "mid_loop_stale"
    for suite in ("gsm8k", "kimi_tool_call_schema", "kimi_tool_call_schema_full"):
        _seed_stale_suite(results_dir, suite)

    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema,kimi_tool_call_schema_full",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 1, _output(proc)
    assert "FATAL: server down before kimi_tool_call_schema" in proc.stdout
    assert (results_dir / "gate" / "results_gsm8k.json").exists()
    # Neither the broken suite nor the never-reached third suite retains stale
    # gate files or raw folders.
    for skipped in ("kimi_tool_call_schema", "kimi_tool_call_schema_full"):
        assert not (results_dir / "gate" / f"results_{skipped}.json").exists()
        assert not (results_dir / f"results_{skipped}.json").exists()
        assert not (results_dir / skipped).exists()


def test_agentx_eval_client_gsm8k_limit_skips_gate_file_and_clears_stale(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint()
    _, env = _client_env(tmp_path)
    results_dir = tmp_path / "gsm8k_smoke_results"
    _seed_stale_suite(results_dir, "gsm8k")

    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema",
            "--gsm8k-limit",
            "8",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    assert not (results_dir / "gate" / "results_gsm8k.json").exists()
    assert not (results_dir / "results_gsm8k.json").exists()
    assert (results_dir / "gsm8k" / "eval.log").exists()
    summary = (results_dir / "summary.md").read_text()
    assert "### gsm8k: PASS - limit 8, a smoke, not the gate" in summary
    # Vendor suites ignore --gsm8k-limit and still write their gate file.
    assert (results_dir / "gate" / "results_kimi_tool_call_schema.json").exists()

    check_reg = _load_module("check_reg_smoke", _CHECK_REG_SCRIPT)
    loaded = check_reg.load_eval_results(results_dir / "gate")
    assert "gsm8k" not in loaded
    assert loaded["kimi_tool_call_schema"] == {"acc,none": 0.965}


def test_agentx_eval_client_fails_when_results_lack_the_suite(tmp_path, make_endpoint):
    endpoint = make_endpoint()
    ix, env = _client_env(tmp_path)
    # A flat vendor summary instead of results[suite].
    _write_run_eval_stub(ix, {"schema_accuracy": 0.9, "successful_ToolCalls": 19})
    results_dir = tmp_path / "vendor_norm"

    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 1
    assert "does not contain a valid accuracy metric" in proc.stderr
    assert not (results_dir / "gate" / "results_kimi_tool_call_schema.json").exists()
    assert not (results_dir / "results_kimi_tool_call_schema.json").exists()


def test_agentx_eval_client_fails_fast_when_forwarder_exits_early(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(prefix="/gw")
    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(tmp_path / "early_exit_results"),
        ],
        {
            **_TOPOLOGY_ENV,
            "PATH": "/usr/bin:/bin",
            "AGENTX_FORWARD_TIMEOUT_SEC": "0",
        },
        timeout=15,
    )
    assert proc.returncode == 1
    assert "exited before binding a port" in proc.stdout


def _install_tracing_run_eval(
    ix: pathlib.Path, lm_eval_record: pathlib.Path, port_record: pathlib.Path
) -> None:
    """Write a run_eval stub that mimics InferenceX's set -x api_key tracing."""
    (ix / "benchmarks" / "benchmark_lib.sh").write_text(
        f"""#!/bin/bash
run_eval() {{
    local port=""
    while [[ $# -gt 0 ]]; do
        case $1 in
            --port) port="$2"; shift 2 ;;
            *) shift ;;
        esac
    done
    printf '%s\\t%s\\t%s\\n' \\
        "$port" "${{OPENAI_API_KEY:-}}" "${{_UPSTREAM_API_KEY:-}}" >> "{port_record}"
    (
        set -x
        printf '%s\\n' \\
            "lm_eval" "--model_args" "api_key=${{OPENAI_API_KEY:-}}" \\
            >> "{lm_eval_record}"
    )
    curl -sf --max-time 10 -H "Authorization: Bearer ${{OPENAI_API_KEY:-}}" \\
        "http://127.0.0.1:${{port}}/v1/models" >/dev/null || return 1
    mkdir -p "${{EVAL_RESULT_DIR:-.}}"
    if [[ "${{EVAL_FRAMEWORK:-}}" == "kimi-vendor" ]]; then
        local sse
        sse=$(curl -sfN --max-time 10 -H "Content-Type: application/json" \\
            -H "Authorization: Bearer ${{OPENAI_API_KEY:-}}" \\
            -d '{{"model":"m","messages":[],"stream":true}}' \\
            "http://127.0.0.1:${{port}}/v1/chat/completions") || return 1
        [[ "$sse" == *"[DONE]"* ]] || return 1
        cat > "${{EVAL_RESULT_DIR:-.}}/results_kimi_vendor_20260401_120000.json" << JSON
{{
  "results": {{
    "${{EVAL_SUITE}}": {{
      "exact_match,strict-match": 0.965,
      "exact_match_stderr,strict-match": 0.0
    }}
  }}
}}
JSON
    else
        cat > "${{EVAL_RESULT_DIR:-.}}/results_gsm8k.json" << 'JSON'
{{
  "results": {{
    "gsm8k": {{
      "exact_match,flexible-extract": 0.92,
      "exact_match_stderr,flexible-extract": 0.01
    }}
  }}
}}
JSON
    fi
}}
"""
    )


def test_agentx_eval_client_preserves_openai_api_key_for_auth_gateway(
    tmp_path, make_endpoint
):
    secret = "gw-secret-key"
    endpoint = make_endpoint(
        prefix="/gw",
        model_id="moonshotai/Kimi-K3",
        required_api_key=secret,
    )
    ix, env = _client_env(tmp_path, OPENAI_API_KEY=secret)
    # InferenceX's runtime_settings.sh resets OPENAI_API_KEY=EMPTY. Keep that
    # placeholder in run_eval so set -x never logs the gateway secret while
    # _curl_api and loopback_forwarder.py still authenticate every request.
    (ix / "benchmarks" / "runtime_settings.sh").write_text(
        "#!/bin/bash\nexport OPENAI_API_KEY=EMPTY\n"
    )
    lm_eval_record = tmp_path / "lm_eval.argv"
    port_record = tmp_path / "run_eval.env"
    _install_tracing_run_eval(ix, lm_eval_record, port_record)
    results_dir = tmp_path / "auth_results"

    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema,kimi_tool_call_schema_full",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    assert ("GET", "/gw/metrics") in endpoint.requests
    assert ("POST", "/gw/v1/chat/completions") in endpoint.requests
    assert endpoint.seen_auth_headers
    assert all(h == f"Bearer {secret}" for h in endpoint.seen_auth_headers)

    argv_text = lm_eval_record.read_text()
    assert "api_key=EMPTY" in argv_text
    assert secret not in argv_text
    assert secret not in proc.stdout
    assert secret not in proc.stderr
    for suite in ("kimi_tool_call_schema", "kimi_tool_call_schema_full"):
        eval_log = (results_dir / suite / "eval.log").read_text()
        assert "api_key=EMPTY" in eval_log
        assert secret not in eval_log
        assert (results_dir / "gate" / f"results_{suite}.json").exists()
    for line in port_record.read_text().splitlines():
        port_seen, api_key_seen, upstream_key_seen = line.split("\t")
        assert port_seen != str(endpoint.port)
        assert api_key_seen == "EMPTY"
        assert upstream_key_seen == ""


@pytest.mark.parametrize("target_mode", ["server_url", "port"])
def test_agentx_eval_client_authenticated_loopback_uses_forwarder_without_leaking_key(
    tmp_path, make_endpoint, target_mode
):
    secret = "loopback-secret-key"
    endpoint = make_endpoint(
        model_id="moonshotai/Kimi-K3",
        required_api_key=secret,
    )
    ix, env = _client_env(tmp_path, OPENAI_API_KEY=secret)
    (ix / "benchmarks" / "runtime_settings.sh").write_text(
        "#!/bin/bash\nexport OPENAI_API_KEY=EMPTY\n"
    )
    lm_eval_record = tmp_path / "lm_eval.argv"
    port_record = tmp_path / "run_eval.env"
    _install_tracing_run_eval(ix, lm_eval_record, port_record)
    results_dir = tmp_path / f"loopback_auth_{target_mode}"
    target_args = (
        ["--server-url", endpoint.url]
        if target_mode == "server_url"
        else ["--port", str(endpoint.port)]
    )

    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema",
            *target_args,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    assert ("GET", "/metrics") in endpoint.requests
    assert ("POST", "/v1/chat/completions") in endpoint.requests
    assert endpoint.seen_auth_headers
    assert all(h == f"Bearer {secret}" for h in endpoint.seen_auth_headers)

    argv_text = lm_eval_record.read_text()
    assert "api_key=EMPTY" in argv_text
    assert secret not in argv_text
    assert secret not in proc.stdout
    assert secret not in proc.stderr
    for suite in ("gsm8k", "kimi_tool_call_schema"):
        eval_log = (results_dir / suite / "eval.log").read_text()
        assert "api_key=EMPTY" in eval_log
        assert secret not in eval_log
        assert (results_dir / "gate" / f"results_{suite}.json").exists()
    for line in port_record.read_text().splitlines():
        port_seen, api_key_seen, upstream_key_seen = line.split("\t")
        assert port_seen != str(endpoint.port)
        assert api_key_seen == "EMPTY"
        assert upstream_key_seen == ""


def test_agentx_eval_client_save_now_uploads_gate_directory(tmp_path, make_endpoint):
    endpoint = make_endpoint()
    _, env = _client_env(tmp_path)
    fake_bin = tmp_path / "bin"
    gsutil_log = tmp_path / "gsutil.log"
    gsutil_stub = fake_bin / "gsutil"
    gsutil_stub.write_text(f'#!/bin/bash\necho "$*" >> "{gsutil_log}"\n')
    gsutil_stub.chmod(gsutil_stub.stat().st_mode | stat.S_IXUSR)
    results_dir = tmp_path / "gcs_results"

    proc = _run_client(
        [
            "--suites",
            "gsm8k",
            "--server-url",
            endpoint.url,
            "--gcs-root",
            "gs://example-bucket/prefix",
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    calls = gsutil_log.read_text().splitlines()
    assert any(
        f"cp -r {results_dir / 'gate'} gs://example-bucket/prefix/local/gcs_results/"
        in call
        for call in calls
    )


def test_agentx_eval_client_gsm8k_requires_max_model_len_unless_overridden(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(
        model_ids=["model-a", "model-b"],
        include_max_model_len=False,
    )
    _, env = _client_env(tmp_path)
    results_dir = tmp_path / "gsm8k_results"
    args = [
        "--suites",
        "gsm8k",
        "--server-url",
        endpoint.url,
        *_REQUIRED_ARGS,
        "--results-dir",
        str(results_dir),
    ]

    fail_proc = _run_client(args, env)
    assert fail_proc.returncode == 1
    assert "gsm8k requires max_model_len" in fail_proc.stdout

    ok_proc = _run_client(
        [*args, "--model", "model-b", "--max-model-len", "32768"], env
    )
    assert ok_proc.returncode == 0, _output(ok_proc)
    assert "served model: model-b, context 32768" in ok_proc.stdout
    assert (results_dir / "gate" / "results_gsm8k.json").exists()


def test_agentx_eval_client_selects_and_validates_requested_model_from_v1_models(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(
        model_ids=["model-a", "model-b"],
        include_max_model_len=True,
    )
    _, env = _client_env(tmp_path)
    results_dir = tmp_path / "model_lookup_results"
    args = [
        "--suites",
        "gsm8k",
        "--server-url",
        endpoint.url,
        *_REQUIRED_ARGS,
        "--results-dir",
        str(results_dir),
    ]

    ok_proc = _run_client([*args, "--model", "model-b"], env)
    assert ok_proc.returncode == 0, _output(ok_proc)
    assert "served model: model-b, context 65536" in ok_proc.stdout
    assert (results_dir / "gate" / "results_gsm8k.json").exists()

    bad_proc = _run_client([*args, "--model", "model-missing"], env)
    assert bad_proc.returncode == 1
    assert "--model 'model-missing' is not served" in bad_proc.stdout
    assert "model-a, model-b" in bad_proc.stderr


def test_agentx_eval_client_normalizes_single_task_gsm8k_variant_key(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(include_max_model_len=True)
    ix, env = _client_env(tmp_path)
    _write_run_eval_stub(
        ix,
        {
            "results": {
                "gsm8k_cot": {
                    "exact_match,strict-match": 0.91,
                    "exact_match_stderr,strict-match": 0.015,
                }
            }
        },
    )
    results_dir = tmp_path / "gsm8k_cot_results"

    proc = _run_client(
        [
            "--suites",
            "gsm8k",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    check_reg = _load_module("check_reg_gsm8k_cot", _CHECK_REG_SCRIPT)
    loaded = check_reg.load_eval_results(results_dir / "gate")
    assert loaded["gsm8k"] == {"acc,none": 0.91, "acc_stderr,none": 0.015}


def test_agentx_eval_client_fails_on_malformed_models_json(tmp_path, make_endpoint):
    endpoint = make_endpoint(models_raw_body=b"{not json")

    proc = _run_client(
        [
            "--suites",
            "gsm8k",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            "--results-dir",
            str(tmp_path / "bad_models"),
        ],
        {**_TOPOLOGY_ENV, "PATH": "/usr/bin:/bin"},
        timeout=15,
    )
    assert proc.returncode == 1
    assert "FATAL: cannot parse /v1/models" in proc.stdout


def test_forwarder_returns_502_when_upstream_is_unreachable(make_forwarder):
    closed_port = _free_port()
    host, port = make_forwarder(f"http://127.0.0.1:{closed_port}")
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
    finally:
        conn.close()
    assert resp.status == 502
    assert body == b"502 Bad Gateway"


def test_forwarder_returns_502_on_truncated_content_length(make_forwarder):
    """IncompleteRead from a truncated upstream body produces 502, not empty reply."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def serve_once() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 100\r\n"
                b"\r\n"
                b"short"
            )
        finally:
            conn.close()
            listener.close()

    t = threading.Thread(target=serve_once, daemon=True)
    t.start()
    host, port = make_forwarder(f"http://127.0.0.1:{up_port}")
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
    finally:
        conn.close()
        t.join(timeout=5)
    assert resp.status == 502
    assert body == b"502 Bad Gateway"


def test_forwarder_does_not_inject_502_after_streaming_headers_sent(make_forwarder):
    """A mid-stream upstream reset closes the connection without a second HTTP reply."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def serve_broken_chunked() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            # Chunked SSE response that stops before the terminating 0\r\n\r\n chunk.
            chunk = b"data: hello\n\n"
            header = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"\r\n"
                + f"{len(chunk):x}\r\n".encode("ascii")
                + chunk
                + b"\r\n"
                + b"50\r\npartial"
            )
            conn.sendall(header)
        finally:
            conn.close()
            listener.close()

    t = threading.Thread(target=serve_broken_chunked, daemon=True)
    t.start()
    host, port = make_forwarder(f"http://127.0.0.1:{up_port}")
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("POST", "/v1/chat/completions", body=b'{"stream":true}')
        resp = conn.getresponse()
        body = resp.read()
    finally:
        conn.close()
        t.join(timeout=5)
    assert resp.status == 200
    assert b"data: hello\n\n" in body
    assert b"HTTP/1.1 502" not in body
    assert b"502 Bad Gateway" not in body


def test_forwarder_streams_sse_chunks_immediately(make_forwarder):
    """read1() flushes the first SSE event before the upstream finishes the stream."""
    first_chunk_received = threading.Event()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def serve_sse() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Connection: close\r\n"
                b"\r\n"
                b"data: first\n\n"
            )
            # Only send the second chunk after the client already received the first.
            # If the forwarder used resp.read(4096) instead of read1(4096), this wait
            # would time out because the first chunk is far smaller than 4096 bytes.
            if first_chunk_received.wait(timeout=3.0):
                conn.sendall(b"data: second\n\n")
        finally:
            conn.close()
            listener.close()

    t = threading.Thread(target=serve_sse, daemon=True)
    t.start()
    host, port = make_forwarder(f"http://127.0.0.1:{up_port}", timeout=5.0)
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("POST", "/v1/chat/completions", body=b'{"stream":true}')
        resp = conn.getresponse()
        assert resp.status == 200
        first = resp.read1(4096)
        assert first == b"data: first\n\n"
        first_chunk_received.set()
        rest = resp.read()
        assert rest == b"data: second\n\n"
    finally:
        conn.close()
        t.join(timeout=5)


def test_forwarder_respects_configurable_timeout(make_forwarder):
    """A hung upstream returns 502 promptly when configured with a short timeout."""
    release = threading.Event()
    released = False
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def hang() -> None:
        nonlocal released
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            released = release.wait(timeout=15.0)
        finally:
            conn.close()
            listener.close()

    t = threading.Thread(target=hang, daemon=True)
    t.start()
    host, port = make_forwarder(f"http://127.0.0.1:{up_port}", timeout=0.3)
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
    finally:
        release.set()
        conn.close()
        t.join(timeout=5)
    assert resp.status == 502
    assert body == b"502 Bad Gateway"
    assert released is True


@pytest.mark.parametrize("raw_timeout", ["0", "-1", "nan", "inf", "abc"])
def test_forwarder_rejects_invalid_timeout(tmp_path, capsys, raw_timeout):
    mod = _load_module("loopback_forwarder_invalid_timeout", _FORWARDER_SCRIPT)
    with pytest.raises(ValueError):
        mod.parse_timeout(raw_timeout)
    port_file = tmp_path / "port.txt"
    rc = mod.main(["http://127.0.0.1:8000", str(port_file), "--timeout", raw_timeout])
    assert rc == 2
    assert not port_file.exists()
    assert "loopback_forwarder.py:" in capsys.readouterr().err


def test_forwarder_forces_identity_encoding_and_strips_hop_by_hop_headers(
    make_forwarder,
):
    """Upstream receives Accept-Encoding: identity and no hop-by-hop headers."""
    seen_headers: list[dict[str, str]] = []

    class GzipCapableHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            raw = b'{"ok":true}'
            if "gzip" in self.headers.get("Accept-Encoding", "").lower():
                payload = gzip.compress(raw)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GzipCapableHandler)
    threading.Thread(target=up.serve_forever, args=(0.05,), daemon=True).start()
    try:
        host, port = make_forwarder(f"http://127.0.0.1:{up.server_address[1]}")
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request(
                "GET",
                "/v1/models",
                headers={
                    "Accept-Encoding": "gzip, deflate",
                    "Connection": "keep-alive, X-Custom-Hop",
                    "Keep-Alive": "timeout=5",
                    "Proxy-Authorization": "Basic abc",
                    "TE": "trailers",
                    "Upgrade": "h2c",
                    "X-Custom-Hop": "drop-me",
                    "X-End-To-End": "keep-me",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
        finally:
            conn.close()
    finally:
        up.shutdown()
        up.server_close()

    assert resp.status == 200
    assert json.loads(body) == {"ok": True}
    assert len(seen_headers) == 1
    hdrs = seen_headers[0]
    assert hdrs.get("accept-encoding") == "identity"
    assert hdrs.get("x-end-to-end") == "keep-me"
    for forbidden in (
        "keep-alive",
        "proxy-authorization",
        "te",
        "upgrade",
        "x-custom-hop",
    ):
        assert forbidden not in hdrs


def test_forwarder_rejects_chunked_post_with_411(make_forwarder, make_endpoint):
    ep = make_endpoint()
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"2\r\n{}\r\n0\r\n\r\n"
        )
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 411 ")
    assert b"Connection: close" in raw
    assert ep.requests == []


@pytest.mark.parametrize("bad_clen", ["abc", "-5", "1.5"])
def test_forwarder_rejects_invalid_content_length_with_400(
    make_forwarder, make_endpoint, bad_clen
):
    ep = make_endpoint()
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Length: {bad_clen}\r\n"
            f"\r\n".encode("ascii")
        )
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 400 ")
    assert ep.requests == []


def test_forwarder_rejects_duplicate_content_length_with_400(
    make_forwarder, make_endpoint
):
    ep = make_endpoint()
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 2\r\n"
            b"Content-Length: 2\r\n"
            b"\r\n"
            b"{}"
        )
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 400 ")
    assert ep.requests == []


@pytest.mark.parametrize("bad_path", ["//evil.example/v1/models", "http://evil/v1"])
def test_forwarder_rejects_non_origin_path_with_400(
    make_forwarder, make_endpoint, bad_path
):
    ep = make_endpoint()
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            f"GET {bad_path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii")
        )
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 400 ")
    assert ep.requests == []


def test_forwarder_passes_through_http_error_status_and_body(make_forwarder):
    class ErrorHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            body = b'{"error":"rate limited"}'
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ErrorHandler)
    threading.Thread(target=up.serve_forever, args=(0.05,), daemon=True).start()
    try:
        host, port = make_forwarder(f"http://127.0.0.1:{up.server_address[1]}")
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read()
        finally:
            conn.close()
    finally:
        up.shutdown()
        up.server_close()

    assert resp.status == 429
    assert json.loads(body) == {"error": "rate limited"}


def test_forwarder_substitutes_openai_api_key_when_missing_or_empty(
    make_forwarder, make_endpoint
):
    ep = make_endpoint(prefix="/gw")
    host, port = make_forwarder(ep.url, api_key="real-gw-token")
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer EMPTY"})
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer "})
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
        conn.request(
            "GET", "/v1/models", headers={"Authorization": "Bearer explicit-caller"}
        )
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
    finally:
        conn.close()

    assert ep.seen_auth_headers == [
        "Bearer real-gw-token",
        "Bearer real-gw-token",
        "Bearer real-gw-token",
        "Bearer explicit-caller",
    ]

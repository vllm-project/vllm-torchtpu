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
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import threading
from typing import Any

import pytest

from tests.scripts.conftest import chat_completion

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SWEEP_LIB = (
    _REPO_ROOT / "scripts" / "vllm" / "benchmark" / "inferencex" / "sweep_lib.sh"
)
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


def _make_eval_gateway(
    make_gateway: Any,
    prefix: str = "",
    *,
    model_id: str = "moonshotai/Kimi-K3",
    model_ids: list[str] | None = None,
    max_model_len: int | None = 65536,
    required_api_key: str | None = None,
    models_reply: Any = None,
    metrics_reply: Any = None,
    omit_metrics: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "required_api_key": required_api_key,
        "models_reply": models_reply,
        "chat_reply": lambda _payload: chat_completion("ok"),
        "max_model_len": max_model_len,
    }
    if omit_metrics:
        kwargs["metrics_reply"] = None
    elif metrics_reply is not None:
        kwargs["metrics_reply"] = metrics_reply
    return make_gateway(
        prefix,
        [model_id] if model_ids is None else model_ids,
        **kwargs,
    )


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


def _client_env(
    tmp_path: pathlib.Path, **extra: str
) -> tuple[pathlib.Path, list[str], dict[str, str]]:
    """Return a fake InferenceX checkout, scratch args, and the client env."""
    scratch = tmp_path / "scratch"
    ix = _make_fake_inferencex(scratch)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _install_fast_sleep(fake_bin)
    env = {
        **_TOPOLOGY_ENV,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        **extra,
    }
    return ix, ["--scratch-dir", str(scratch)], env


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


def test_agentx_eval_client_remote_url_and_schema_normalization(tmp_path, make_gateway):
    endpoint = _make_eval_gateway(
        make_gateway, prefix="/gw", model_id="moonshotai/Kimi-K3"
    )
    _, scratch_args, env = _client_env(tmp_path)
    results_dir = tmp_path / "eval_results"

    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema_full",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            *scratch_args,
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


def test_agentx_eval_client_drains_between_suites_on_empty_body_404_metrics(
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(make_gateway, omit_metrics=True)
    _, scratch_args, env = _client_env(tmp_path)
    results_dir = tmp_path / "no_metrics_results"

    # An empty-body /metrics 404 has to read as drained. Read as unreachable,
    # the drain between the suites waits out its 1800 s timeout and times out.
    proc = _run_client(
        [
            "--suites",
            "gsm8k,kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            *scratch_args,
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


@pytest.mark.parametrize(
    ("metrics_reply", "expected_rc", "expected_out"),
    [
        pytest.param((404, b""), 0, "0", id="empty_body_404"),
        pytest.param((404, b'{"detail":"not found"}'), 0, "0", id="json_404"),
        pytest.param((401, b'{"error":"unauthorized"}'), 1, "", id="non_empty_401"),
        pytest.param((503, b"service unavailable"), 1, "", id="non_empty_503"),
        pytest.param((500, b""), 1, "", id="empty_500"),
        pytest.param(
            (
                200,
                b"vllm:num_requests_running 2\n"
                b'vllm:num_requests_waiting{model="m"} 3\n'
                b'vllm:num_requests_waiting_by_reason{reason="preempt"} 99\n',
            ),
            0,
            "5",
            id="prometheus_200",
        ),
    ],
)
def test_sweep_lib_ix_engine_queue_depth_checks_http_status_code(
    make_gateway, metrics_reply, expected_rc, expected_out
):
    gw = _make_eval_gateway(make_gateway, metrics_reply=metrics_reply)
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'IX_SERVER_URL="{gw.url}"; source "{_SWEEP_LIB}" && ix_engine_queue_depth',
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == expected_rc, _output(proc)
    assert proc.stdout.strip() == expected_out


def test_sweep_lib_bearer_auth_for_server_alive_and_queue_depth(make_gateway):
    secret = "sweep-lib-secret"
    gw = _make_eval_gateway(
        make_gateway,
        required_api_key=secret,
        metrics_reply=(200, b"vllm:num_requests_running 1\n"),
    )
    # Without token both fail.
    no_auth = subprocess.run(
        [
            "bash",
            "-c",
            f'IX_SERVER_URL="{gw.url}"; source "{_SWEEP_LIB}" && '
            "! server_alive && ! ix_engine_queue_depth",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert no_auth.returncode == 0, _output(no_auth)

    # With IX_API_KEY set, both succeed; EMPTY is ignored and still fails.
    with_auth = subprocess.run(
        [
            "bash",
            "-c",
            f'IX_SERVER_URL="{gw.url}"; source "{_SWEEP_LIB}" && '
            '! IX_API_KEY="EMPTY" server_alive && '
            f'IX_API_KEY="{secret}" server_alive && '
            f'd1=$(IX_API_KEY="{secret}" ix_engine_queue_depth) && '
            'echo "$d1"',
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert with_auth.returncode == 0, _output(with_auth)
    assert with_auth.stdout.strip() == "1"


def test_sweep_lib_passes_bearer_token_on_stdin_not_argv(tmp_path, make_gateway):
    secret = "sweep-lib-stdin-secret"
    real_curl = shutil.which("curl")
    assert real_curl is not None
    gw = _make_eval_gateway(
        make_gateway,
        required_api_key=secret,
        metrics_reply=(200, b"vllm:num_requests_running 2\n"),
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log_file = tmp_path / "curl_calls.jsonl"
    shim_py = tmp_path / "curl_shim.py"
    shim_py.write_text(
        "import json, os, pathlib, subprocess, sys\n"
        "stdin_data = sys.stdin.read()\n"
        f"log = pathlib.Path({str(log_file)!r})\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(\n"
        "        json.dumps(\n"
        "            {\n"
        "                'argv': sys.argv[1:],\n"
        "                'stdin': stdin_data,\n"
        "                'has_ix_api_key_env': 'IX_API_KEY' in os.environ,\n"
        "            }\n"
        "        )\n"
        "        + '\\n'\n"
        "    )\n"
        f"proc = subprocess.run([{real_curl!r}, *sys.argv[1:]], "
        "input=stdin_data, text=True)\n"
        "sys.exit(proc.returncode)\n",
        encoding="utf-8",
    )
    curl_wrapper = fake_bin / "curl"
    curl_wrapper.write_text(
        "#!/bin/bash\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(shim_py))} "$@"\n',
        encoding="utf-8",
    )
    curl_wrapper.chmod(curl_wrapper.stat().st_mode | stat.S_IXUSR)

    env = {
        **{k: v for k, v in os.environ.items() if k != "IX_API_KEY"},
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
    }
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'IX_SERVER_URL="{gw.url}"; source "{_SWEEP_LIB}" && '
            'IX_API_KEY="EMPTY" && ! server_alive && '
            f'IX_API_KEY="{secret}" && server_alive && '
            "d=$(ix_engine_queue_depth) && "
            'echo "$d"',
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, _output(proc)
    assert proc.stdout.strip() == "2"

    calls = [
        json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 3
    empty_call, alive_call, queue_call = calls
    assert empty_call["stdin"] == ""
    assert all(secret not in arg for arg in empty_call["argv"]), empty_call["argv"]
    assert "-H" not in empty_call["argv"]
    assert not empty_call["has_ix_api_key_env"]
    for authed_call in (alive_call, queue_call):
        assert all(secret not in arg for arg in authed_call["argv"]), authed_call[
            "argv"
        ]
        assert authed_call["stdin"] == f"Authorization: Bearer {secret}\n"
        assert not authed_call["has_ix_api_key_env"]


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
        pytest.param(0, "No results_*.json found for gsm8k", id="no_results_json"),
    ],
)
def test_agentx_eval_client_fails_and_removes_stale_results_json(
    tmp_path, make_gateway, rc, error
):
    endpoint = _make_eval_gateway(make_gateway)
    ix, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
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
    tmp_path, make_gateway, failure_mode
):
    results_dir = tmp_path / f"early_stale_{failure_mode}"
    _seed_stale_suite(results_dir, "gsm8k")
    _seed_stale_suite(results_dir, "kimi_tool_call_schema")
    _seed_stale_suite(results_dir, "kimi_tool_call_schema_full")

    extra_args: list[str] = []
    if failure_mode == "checkout_fail":
        endpoint = _make_eval_gateway(make_gateway)
        server_url = endpoint.url
        env = {
            **_TOPOLOGY_ENV,
            "PATH": "/usr/bin:/bin",
        }
        # Abbreviated commit ref fails inside ix_checkout before the suite loop.
        extra_args = [
            "--scratch-dir",
            str(tmp_path / "empty_scratch"),
            "--ix-ref",
            "deadbeef",
        ]
        expected_rc = 2
    else:
        server_url = f"http://127.0.0.1:{_free_port()}"
        _, extra_args, env = _client_env(tmp_path)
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
    tmp_path, make_gateway
):
    kill_marker = tmp_path / "kill_server"
    endpoint = _make_eval_gateway(
        make_gateway,
        models_reply=lambda: (
            (503, b'{"error":"server down"}') if kill_marker.exists() else None
        ),
    )
    ix, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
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
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(make_gateway)
    _, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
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


def test_agentx_eval_client_fails_when_results_lack_the_suite(tmp_path, make_gateway):
    endpoint = _make_eval_gateway(make_gateway)
    ix, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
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
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(make_gateway, prefix="/gw")
    proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            "--forward-timeout",
            "0",
            *_REQUIRED_ARGS,
            "--results-dir",
            str(tmp_path / "early_exit_results"),
        ],
        {
            **_TOPOLOGY_ENV,
            "PATH": "/usr/bin:/bin",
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
        "$port" "${{OPENAI_API_KEY:-}}" "${{IX_API_KEY:-}}" >> "{port_record}"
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


@pytest.mark.parametrize(
    "caller_key",
    ["gw-secret-key", "  gw-secret-key\n"],
    ids=["plain", "padded_with_whitespace"],
)
def test_agentx_eval_client_keeps_run_eval_key_empty_while_gateway_auth_works(
    tmp_path, make_gateway, caller_key
):
    secret = "gw-secret-key"
    endpoint = _make_eval_gateway(
        make_gateway,
        prefix="/gw",
        model_id="moonshotai/Kimi-K3",
        required_api_key=secret,
    )
    ix, scratch_args, env = _client_env(tmp_path, OPENAI_API_KEY=caller_key)
    # InferenceX's runtime_settings.sh resets OPENAI_API_KEY=EMPTY. Keep that
    # placeholder in run_eval so set -x never logs the gateway secret while
    # sweep_lib.sh probes, endpoint_url.py, and loopback_forwarder.py still
    # authenticate every request.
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
            *scratch_args,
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
    tmp_path, make_gateway, target_mode
):
    secret = "loopback-secret-key"
    endpoint = _make_eval_gateway(
        make_gateway,
        model_id="moonshotai/Kimi-K3",
        required_api_key=secret,
    )
    ix, scratch_args, env = _client_env(tmp_path, OPENAI_API_KEY=secret)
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
            *scratch_args,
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


def test_agentx_eval_client_save_now_uploads_gate_directory(tmp_path, make_gateway):
    endpoint = _make_eval_gateway(make_gateway)
    _, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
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
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(
        make_gateway,
        model_ids=["model-a", "model-b"],
        max_model_len=None,
    )
    _, scratch_args, env = _client_env(tmp_path)
    results_dir = tmp_path / "gsm8k_results"
    args = [
        "--suites",
        "gsm8k",
        "--server-url",
        endpoint.url,
        *_REQUIRED_ARGS,
        *scratch_args,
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
    assert "WARNING: --max-model-len" not in ok_proc.stdout
    assert (results_dir / "gate" / "results_gsm8k.json").exists()

    # Non-gsm8k suites must succeed when /v1/models omits max_model_len and
    # --max-model-len is not passed (verifies the NEEDS_GSM8K=1 guard).
    kimi_results_dir = tmp_path / "kimi_no_max_len_results"
    kimi_proc = _run_client(
        [
            "--suites",
            "kimi_tool_call_schema",
            "--server-url",
            endpoint.url,
            *_REQUIRED_ARGS,
            *scratch_args,
            "--results-dir",
            str(kimi_results_dir),
        ],
        env,
    )
    assert kimi_proc.returncode == 0, _output(kimi_proc)
    assert (kimi_results_dir / "gate" / "results_kimi_tool_call_schema.json").exists()


def test_agentx_eval_client_keeps_server_max_model_len_and_warns_on_mismatch(
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(make_gateway, max_model_len=65536)
    _, scratch_args, env = _client_env(tmp_path)
    results_dir = tmp_path / "max_len_mismatch"

    proc = _run_client(
        [
            "--suites",
            "gsm8k",
            "--server-url",
            endpoint.url,
            "--max-model-len",
            "32768",
            *_REQUIRED_ARGS,
            *scratch_args,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    assert (
        "WARNING: --max-model-len 32768 but the server reports 65536; "
        "using the server's" in proc.stdout
    )
    assert "served model: moonshotai/Kimi-K3, context 65536" in proc.stdout


def test_agentx_eval_client_selects_and_validates_requested_model_from_v1_models(
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(
        make_gateway,
        model_ids=["model-a", "model-b"],
        max_model_len=65536,
    )
    _, scratch_args, env = _client_env(tmp_path)
    results_dir = tmp_path / "model_lookup_results"
    args = [
        "--suites",
        "gsm8k",
        "--server-url",
        endpoint.url,
        *_REQUIRED_ARGS,
        *scratch_args,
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
    tmp_path, make_gateway
):
    endpoint = _make_eval_gateway(make_gateway, max_model_len=65536)
    ix, scratch_args, env = _client_env(tmp_path)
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
            *scratch_args,
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    assert proc.returncode == 0, _output(proc)
    check_reg = _load_module("check_reg_gsm8k_cot", _CHECK_REG_SCRIPT)
    loaded = check_reg.load_eval_results(results_dir / "gate")
    assert loaded["gsm8k"] == {"acc,none": 0.91, "acc_stderr,none": 0.015}


def test_agentx_eval_client_fails_on_malformed_models_json(tmp_path, make_gateway):
    endpoint = _make_eval_gateway(make_gateway, models_reply=(200, b"{not json"))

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
    assert "FATAL: cannot read /v1/models" in proc.stdout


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


@pytest.mark.parametrize(
    "raw_upstream",
    [
        pytest.param(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"d\r\ndata: hello\n\n\r\n"
            b"50\r\npartial",
            id="broken_chunked_mid_chunk",
        ),
        pytest.param(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"d\r\ndata: hello\n\n\r\n",
            id="chunked_missing_zero_chunk",
        ),
        pytest.param(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Content-Length: 100\r\n"
            b"\r\n"
            b"data: hello\n\n",
            id="truncated_content_length_sse",
        ),
    ],
)
def test_forwarder_omits_terminating_chunk_on_upstream_stream_failure(
    make_forwarder, raw_upstream
):
    """Mid-stream upstream failure omits 0\\r\\n\\r\\n so clients detect truncation."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def serve_broken() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(raw_upstream)
        finally:
            conn.close()
            listener.close()

    t = threading.Thread(target=serve_broken, daemon=True)
    t.start()
    host, port = make_forwarder(f"http://127.0.0.1:{up_port}")
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("POST", "/v1/chat/completions", body=b'{"stream":true}')
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.headers.get("Transfer-Encoding") == "chunked"
        with pytest.raises(http.client.IncompleteRead) as excinfo:
            resp.read()
    finally:
        conn.close()
        t.join(timeout=5)
    assert b"data: hello\n\n" in excinfo.value.partial
    assert b"HTTP/1.1 502" not in excinfo.value.partial
    assert b"502 Bad Gateway" not in excinfo.value.partial


def test_forwarder_streams_sse_chunks_immediately(make_forwarder):
    """read1() flushes the first SSE event and terminates chunked encoding cleanly."""
    first_chunk_received = threading.Event()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    up_port = listener.getsockname()[1]

    def serve_sse() -> None:
        conn, _ = listener.accept()
        try:
            # Drain both the headers and the 15-byte POST body so close() sends
            # a clean FIN instead of a TCP RST from unread socket data.
            req_buf = b""
            while b"\r\n\r\n" not in req_buf:
                req_buf += conn.recv(4096)
            head, _, tail = req_buf.partition(b"\r\n\r\n")
            clen = 0
            for line in head.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    clen = int(line.split(b":", 1)[1].strip())
            while len(tail) < clen:
                tail += conn.recv(4096)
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
        assert resp.headers.get("Transfer-Encoding") == "chunked"
        first = resp.read1(4096)
        assert first == b"data: first\n\n"
        first_chunk_received.set()
        rest = resp.read()
        assert rest == b"data: second\n\n"
    finally:
        conn.close()
        t.join(timeout=5)


def test_forwarder_writes_zero_chunk_on_clean_stream_wire_level(
    make_forwarder, make_gateway
):
    gw = _make_eval_gateway(make_gateway)
    host, port = make_forwarder(gw.url)
    body = b'{"model":"m","messages":[],"stream":true}'
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n".encode("ascii")
            + body
        )
        raw = b""
        while chunk := sock.recv(4096):
            raw += chunk
    assert raw.startswith(b"HTTP/1.1 200 ")
    assert b"Transfer-Encoding: chunked\r\n" in raw
    assert raw.endswith(b"\r\n0\r\n\r\n")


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


def test_forwarder_rejects_chunked_post_with_411(make_forwarder, make_gateway):
    ep = _make_eval_gateway(make_gateway)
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
    make_forwarder, make_gateway, bad_clen
):
    ep = _make_eval_gateway(make_gateway)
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
    make_forwarder, make_gateway
):
    ep = _make_eval_gateway(make_gateway)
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


def test_forwarder_rejects_short_request_body_with_400(make_forwarder, make_gateway):
    """A client disconnecting mid-body gets 400 before anything reaches upstream."""
    ep = _make_eval_gateway(make_gateway)
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 50\r\n"
            b"\r\n"
            b"short"
        )
        sock.shutdown(socket.SHUT_WR)
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 400 ")
    assert b"Connection: close" in raw
    assert ep.requests == []


@pytest.mark.parametrize("bad_path", ["//evil.example/v1/models", "http://evil/v1"])
def test_forwarder_rejects_non_origin_path_with_400(
    make_forwarder, make_gateway, bad_path
):
    ep = _make_eval_gateway(make_gateway)
    host, port = make_forwarder(ep.url)
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(
            f"GET {bad_path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii")
        )
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 400 ")
    assert ep.requests == []


@pytest.mark.parametrize(
    ("method", "status"),
    [
        ("POST", 301),
        ("POST", 302),
        ("POST", 303),
        ("GET", 307),
    ],
)
def test_forwarder_does_not_follow_redirects_or_leak_auth(
    make_forwarder, make_gateway, method, status
):
    target = _make_eval_gateway(make_gateway)
    location = f"{target.url}/v1/models"

    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _redirect(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = b'{"redirected":true}'
            self.send_response(status)
            self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._redirect()

        def do_POST(self) -> None:
            self._redirect()

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threading.Thread(target=up.serve_forever, args=(0.05,), daemon=True).start()
    try:
        host, port = make_forwarder(
            f"http://127.0.0.1:{up.server_address[1]}", api_key="secret-token"
        )
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            body_arg = b'{"prompt":"hi"}' if method == "POST" else None
            conn.request(method, "/v1/chat/completions", body=body_arg)
            resp = conn.getresponse()
            body = resp.read()
        finally:
            conn.close()
    finally:
        up.shutdown()
        up.server_close()

    assert resp.status == status
    assert resp.headers.get("Location") == location
    assert json.loads(body) == {"redirected": True}
    assert target.requests == []
    assert target.seen_auth_headers == []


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
    make_forwarder, make_gateway
):
    ep = _make_eval_gateway(make_gateway, prefix="/gw")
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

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
"""Tests for 1P1D disaggregated evaluation flows on Qwen3.5-397B and Kimi-K3."""

import http.server
import json
import pathlib
import socket
import stat
import subprocess
import threading
from typing import Any

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DISAGG_BENCHMARK = _REPO_ROOT / ".buildkite" / "kubernetes" / "disagg_benchmark.sh"
_K3_CLIENT_POD = _REPO_ROOT / ".buildkite" / "kubernetes" / "k3_agentx_client_pod.sh"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _valid_schema_reply(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a schema-valid JSON object for any json_schema_default.yaml case."""
    rf = payload.get("response_format") or {}
    schema = (rf.get("json_schema") or {}).get("schema") or {}
    props = schema.get("properties", {})
    if "users" in props:
        obj: Any = {
            "users": [
                {
                    "name": "a",
                    "age": 1,
                    "email": "a@b.c",
                    "is_active": True,
                    "role": "user",
                }
                for _ in range(10)
            ]
        }
    elif "house" in props:
        obj = {
            "name": "Harry Potter",
            "house": "Gryffindor",
            "blood status": "Half-blood",
            "occupation": "auror",
            "wand": {"wood": "Holly", "core": "Phoenix", "length": 11},
            "alive": "Alive",
            "patronus": "Stag",
            "bogart": "Dementor",
        }
    else:
        obj = {
            "tool_name": "query_logs",
            "arguments": {"service": "gateway", "limit": 10, "severity": "ERROR"},
        }
    return {
        "choices": [{"message": {"content": json.dumps(obj)}, "finish_reason": "stop"}]
    }


class _MockDisaggEndpoint:
    """Local HTTP endpoint serving health, metrics, models, and chat completions."""

    def __init__(self, prefix: str = "", model_id: str = "moonshotai/Kimi-K3"):
        self.prefix = prefix
        self.model_id = model_id
        self.requests: list[tuple[str, str]] = []
        self.chat_payloads: list[dict[str, Any]] = []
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

            def do_GET(self) -> None:
                endpoint.requests.append(("GET", self.path))
                if self.path in (
                    f"{endpoint.prefix}/health",
                    "/health",
                    "/healthcheck",
                ):
                    self._send(200, b'{"status":"ok"}', "application/json")
                elif self.path in (f"{endpoint.prefix}/metrics", "/metrics"):
                    self._send(
                        200,
                        b'vllm:cache_config_info{block_size="1296"} 1\n'
                        b"vllm:num_requests_running 0\n"
                        b"vllm:num_requests_waiting 0\n",
                        "text/plain",
                    )
                elif self.path == f"{endpoint.prefix}/v1/models":
                    card = {
                        "data": [
                            {
                                "id": endpoint.model_id,
                                "max_model_len": 65536,
                            }
                        ]
                    }
                    self._send(
                        200, json.dumps(card).encode("utf-8"), "application/json"
                    )
                else:
                    self._send(404, b"{}", "application/json")

            def do_POST(self) -> None:
                endpoint.requests.append(("POST", self.path))
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if self.path == f"{endpoint.prefix}/v1/chat/completions":
                    endpoint.chat_payloads.append(payload)
                    reply = _valid_schema_reply(payload)
                    self._send(
                        200, json.dumps(reply).encode("utf-8"), "application/json"
                    )
                else:
                    self._send(404, b"{}", "application/json")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}{prefix}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def make_endpoint():
    endpoints: list[_MockDisaggEndpoint] = []

    def _make(
        prefix: str = "", model_id: str = "moonshotai/Kimi-K3"
    ) -> _MockDisaggEndpoint:
        ep = _MockDisaggEndpoint(prefix=prefix, model_id=model_id)
        endpoints.append(ep)
        return ep

    yield _make
    for ep in endpoints:
        ep.close()


def _install_disagg_stubs(bin_dir: pathlib.Path, endpoint_port: int) -> None:
    """Install stub vllm-router, vllm, lm_eval, pip, and buildkite-agent."""
    router_stub = bin_dir / "vllm-router"
    router_stub.write_text(
        f"""#!/usr/bin/env python3
import http.server, json, pathlib, sys, urllib.request

log_dir = pathlib.Path({str(bin_dir.parent)!r})
(log_dir / "vllm-router.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
upstream = "http://127.0.0.1:{endpoint_port}"

class Proxy(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        with urllib.request.urlopen(upstream + self.path) as r:
            body = r.read()
            self.send_response(r.status)
            ctype = r.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = urllib.request.Request(
            upstream + self.path,
            data=self.rfile.read(n),
            headers={{"Content-Type": "application/json"}},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            body = r.read()
            self.send_response(r.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

http.server.ThreadingHTTPServer(("127.0.0.1", port), Proxy).serve_forever()
"""
    )
    router_stub.chmod(router_stub.stat().st_mode | stat.S_IXUSR)

    vllm_stub = bin_dir / "vllm"
    vllm_stub.write_text(
        """#!/bin/bash
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/vllm.args"
out=""
for arg in "$@"; do
    case "$arg" in
        --result-file=*) out="${arg#--result-file=}" ;;
    esac
done
if [ -z "$out" ]; then
    while [[ $# -gt 0 ]]; do
        case $1 in
            --result-filename) out="$2"; shift 2 ;;
            *) shift ;;
        esac
    done
fi
if [ -n "$out" ]; then
    mkdir -p "$(dirname "$out")"
    printf '%s\n' '{"completed": 8, "failed": 0, '\
        '"output_throughput": 100.0, "total_token_throughput": 800.0, '\
        '"median_tpot_ms": 20.0}' > "$out"
fi
"""
    )
    vllm_stub.chmod(vllm_stub.stat().st_mode | stat.S_IXUSR)

    lm_eval_stub = bin_dir / "lm_eval"
    lm_eval_stub.write_text(
        """#!/bin/bash
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/lm_eval.args"
task=""
out=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --tasks) task="$2"; shift 2 ;;
        --output_path) out="$2"; shift 2 ;;
        *) shift ;;
    esac
done
cat > "$out/results_${task}.json" << JSON
{
  "results": {
    "${task}": {
      "exact_match,custom-extract": 0.84,
      "exact_match_stderr,custom-extract": 0.01,
      "exact_match,flexible-extract": 0.92,
      "exact_match_stderr,flexible-extract": 0.01
    }
  }
}
JSON
"""
    )
    lm_eval_stub.chmod(lm_eval_stub.stat().st_mode | stat.S_IXUSR)

    for noop in ("pip", "buildkite-agent", "sleep"):
        p = bin_dir / noop
        p.write_text(
            '#!/bin/bash\nprintf "%s\\n" "$@" >> "$STUB_LOG_DIR/'
            + noop
            + '.args"\nexit 0\n'
        )
        p.chmod(p.stat().st_mode | stat.S_IXUSR)


def _stub_env(tmp_path: pathlib.Path, endpoint_port: int) -> dict[str, str]:
    """Put the stubs on PATH and return the env every script here runs with."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _install_disagg_stubs(bin_dir, endpoint_port)
    fake_site = tmp_path / "site"
    (fake_site / "vllm").mkdir(parents=True)
    (fake_site / "vllm" / "__init__.py").write_text("")
    return {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "PYTHONPATH": str(fake_site),
        "STUB_LOG_DIR": str(tmp_path),
        "LM_EVAL_REQUEST_CACHE_ROOT": str(tmp_path / "cache"),
    }


def _pod_env(
    tmp_path: pathlib.Path, endpoint: Any, port_var: str, **extra: str
) -> dict[str, str]:
    """Env for a client pod script whose two engines are both ``endpoint``."""
    env = _stub_env(tmp_path, endpoint.port)
    env.update(
        WORKLOAD_NAME="test-1p1d",
        PREFILL_HOST="127.0.0.1",
        DECODE_HOST="127.0.0.1",
        PROXY_PORT=str(_free_port()),
        REPO_DIR=str(_REPO_ROOT),
        ARTIFACTS_DIR=str(tmp_path / "artifacts"),
    )
    env[port_var] = str(endpoint.port)
    env.update(extra)
    return env


def _qwen_env(tmp_path: pathlib.Path, endpoint: Any, **extra: str) -> dict[str, str]:
    return _pod_env(
        tmp_path,
        endpoint,
        "ENGINE_PORT",
        BENCHMARK_RESULTS_DIR=str(tmp_path / "bench_cells"),
        **extra,
    )


def _k3_env(tmp_path: pathlib.Path, endpoint: Any, **extra: str) -> dict[str, str]:
    return _pod_env(tmp_path, endpoint, "PORT", AGENTX_CHIPS="32", **extra)


_LOG_ARGS = 'printf "%s\\n" "$@" >> "$STUB_LOG_DIR/{name}.args"'


def _make_ix_dir(tmp_path: pathlib.Path, agentx_client: str | None = None) -> str:
    """Return an IX_DIR with the real sweep_lib.sh and stubs of both clients.

    Each stub logs its arguments; ``agentx_client`` replaces the replay stub's
    body.
    """
    ix_dir = tmp_path / "ix"
    ix_dir.mkdir()
    (ix_dir / "sweep_lib.sh").symlink_to(
        _REPO_ROOT / "scripts" / "vllm" / "benchmark" / "inferencex" / "sweep_lib.sh"
    )
    bodies = {
        "agentx_client": agentx_client or _LOG_ARGS.format(name="agentx_client"),
        "agentx_eval_client": _LOG_ARGS.format(name="agentx_eval_client"),
    }
    for name, script_body in bodies.items():
        script = ix_dir / f"{name}.sh"
        script.write_text(f"#!/bin/bash\n{script_body}\n")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(ix_dir)


def _run(
    script: pathlib.Path,
    env: dict[str, str],
    cwd: pathlib.Path = _REPO_ROOT,
    timeout: float = 30,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(script)],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _output(proc: subprocess.CompletedProcess) -> str:
    return f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_qwen35_disagg_benchmark_starts_vllm_router_and_runs_eval_flow(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")

    proc = _run(_DISAGG_BENCHMARK, _qwen_env(tmp_path, endpoint))
    assert proc.returncode == 0, _output(proc)

    router_args = (tmp_path / "vllm-router.args").read_text().splitlines()
    assert "--vllm-pd-disaggregation" in router_args
    assert f"http://127.0.0.1:{endpoint.port}" in router_args

    # mmlu_pro and json_schema ran through run_eval_flow.sh against the router's
    # --base-url and passed their regression checks; json_schema used the
    # default task config's 24 prompts.
    eval_dir = tmp_path / "artifacts" / "qwen3.5-397b-fp8-1p1d"
    assert (eval_dir / "eval_check_mmlu_pro.md").exists()
    assert (eval_dir / "eval_check_json_schema.md").exists()
    assert not (eval_dir / "results_gsm8k.json").exists()
    schema = json.loads((eval_dir / "results_json_schema.json").read_text())
    assert schema["meta"]["total_trials"] == 24
    bk_args = (tmp_path / "buildkite-agent.args").read_text().splitlines()
    assert "artifacts/**/*" in bk_args
    assert f"{tmp_path / 'artifacts'}/**/*" not in bk_args


def test_k3_agentx_client_pod_uses_vllm_router_and_runs_eval_flow(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = _k3_env(
        tmp_path, endpoint, IX_DIR=_make_ix_dir(tmp_path), AGENTX_SKIP_REPLAY="1"
    )

    proc = _run(_K3_CLIENT_POD, env)
    assert proc.returncode == 0, _output(proc)

    # Default proxy in kimi-k3-tp8-dp4-ep-agentx.sh is vllm-router.
    router_args = (tmp_path / "vllm-router.args").read_text().splitlines()
    assert "--vllm-pd-disaggregation" in router_args

    eval_dir = tmp_path / "artifacts" / "kimi-k3-tp8-dp4-ep-agentx"
    assert (eval_dir / "results_mmlu_pro.json").exists()
    assert (eval_dir / "eval_check_mmlu_pro.md").exists()
    assert not (eval_dir / "results_json_schema.json").exists()


def test_qwen35_disagg_benchmark_perf_suites_delegates_to_run_eval_flow(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    env = _qwen_env(
        tmp_path, endpoint, DISAGG_PERF_SUITES="bench_serve", DISAGG_EVAL_SUITES="none"
    )

    proc = _run(_DISAGG_BENCHMARK, env)
    # The only baseline is the single-host config's, which a 1P1D pair is not
    # comparable to, so the speed run is recorded but not gated: the stub's
    # 100 tok/s, far below that baseline, still exits 0.
    assert proc.returncode == 0, _output(proc)
    assert "=== Checking Perf Regression ===" not in proc.stdout
    assert list((tmp_path / "bench_cells").glob("pd_disagg_*.json")) == []
    eval_dir = tmp_path / "artifacts" / "qwen3.5-397b-fp8-1p1d"
    assert sorted(eval_dir.glob("isl*_osl*_c*.json")), (
        "expected speed result JSON(s) under artifacts dir"
    )
    vllm_args = (tmp_path / "vllm.args").read_text().splitlines()
    assert "--base-url" in vllm_args
    assert f"http://127.0.0.1:{env['PROXY_PORT']}" in vllm_args


def test_disagg_benchmark_rejects_empty_eval_suites_before_the_cells(
    tmp_path, make_endpoint
):
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")

    proc = _run(
        _DISAGG_BENCHMARK, _qwen_env(tmp_path, endpoint, DISAGG_EVAL_SUITES=" ")
    )
    assert proc.returncode == 2
    assert "DISAGG_EVAL_SUITES cannot be empty" in proc.stderr
    assert not (tmp_path / "vllm-router.args").exists()
    assert not (tmp_path / "vllm.args").exists()


_PROBE_AGENTX_CLIENT = """printf '%s\\n' "$@" >> "$STUB_LOG_DIR/agentx_client.args"
res=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --results-dir) res="$2"; shift 2 ;;
        *) shift ;;
    esac
done
mkdir -p "$res/gsm8k_c4/model"
cat > "$res/gsm8k_c4/model/results_1.json" << 'JSON'
{"results": {"gsm8k": {"exact_match,flexible-extract": 0.94}}}
JSON"""


def test_k3_client_pod_records_the_replay_gsm8k_probe_once(tmp_path, make_endpoint):
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = _k3_env(
        tmp_path,
        endpoint,
        IX_DIR=_make_ix_dir(tmp_path, agentx_client=_PROBE_AGENTX_CLIENT),
    )

    # agentx_client.sh runs GSM8K once (copied to results_gsm8k.json) and
    # run_eval_flow.sh runs only mmlu_pro, never gsm8k a second time.
    proc = _run(_K3_CLIENT_POD, env)
    assert proc.returncode == 0, _output(proc)
    lm_args = (tmp_path / "lm_eval.args").read_text().splitlines()
    tasks = [lm_args[i + 1] for i, a in enumerate(lm_args) if a == "--tasks"]
    assert tasks == ["mmlu_pro"]
    eval_dir = tmp_path / "artifacts" / "kimi-k3-tp8-dp4-ep-agentx"
    assert (eval_dir / "results_gsm8k.json").exists()


@pytest.mark.parametrize(
    "switches",
    [
        pytest.param({"AGENTX_SKIP_POST_EVAL": "1"}, id="replay_only"),
        pytest.param({"AGENTX_EVAL_SMOKE": "1"}, id="smoke"),
        pytest.param(
            {
                "AGENTX_EVAL_JOB": "1",
                "AGENTX_EVAL_SMOKE": "1",
                "K3_EVAL_SUITES": "mmlu_pro",
            },
            id="eval_job_smoke",
        ),
    ],
)
def test_k3_client_pod_skips_run_eval_flow_on_smoke_or_replay_only(
    tmp_path, make_endpoint, switches
):
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = _k3_env(tmp_path, endpoint, IX_DIR=_make_ix_dir(tmp_path), **switches)

    proc = _run(_K3_CLIENT_POD, env)
    assert proc.returncode == 0, _output(proc)
    assert "running run_eval_flow.sh" not in proc.stdout
    assert not (tmp_path / "lm_eval.args").exists()


def test_k3_client_pod_runs_post_eval_when_replay_is_skipped(tmp_path, make_endpoint):
    """Skipping the AgentX replay still runs post-eval when AGENTX_SKIP_POST_EVAL!=1."""
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = _k3_env(
        tmp_path,
        endpoint,
        IX_DIR=_make_ix_dir(tmp_path, agentx_client="exit 99"),
        AGENTX_SKIP_REPLAY="1",
        K3_EVAL_SUITES="none",
    )

    proc = _run(_K3_CLIENT_POD, env)
    assert proc.returncode == 0, _output(proc)
    post_args = (tmp_path / "agentx_eval_client.args").read_text().splitlines()
    assert "--suites" in post_args
    assert "kimi_tool_call_schema_full" in post_args


def test_qwen35_disagg_benchmark_resolves_relative_artifacts_dir(
    tmp_path, make_endpoint
):
    """Relative ARTIFACTS_DIR resolves against caller cwd before cd REPO_DIR."""
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    caller_cwd = tmp_path / "caller_dir"
    caller_cwd.mkdir()
    env = _qwen_env(
        tmp_path,
        endpoint,
        ARTIFACTS_DIR="rel_artifacts",
        DISAGG_PERF_SUITES="bench_serve",
        DISAGG_EVAL_SUITES="mmlu_pro",
    )

    proc = _run(_DISAGG_BENCHMARK, env, cwd=caller_cwd)
    assert proc.returncode == 0, _output(proc)
    resolved = caller_cwd / "rel_artifacts"
    assert (resolved / "proxy.log").exists()
    assert (resolved / "qwen3.5-397b-fp8-1p1d" / "results_mmlu_pro.json").exists()
    assert not (_REPO_ROOT / "rel_artifacts").exists()


def test_common_sh_forwards_1p1d_env_vars():
    common_sh = _REPO_ROOT / ".buildkite" / "kubernetes" / "common.sh"
    expected = {
        "AGENTX_PROXY",
        "AGENTX_SKIP_REPLAY",
        "DISAGG_PROXY",
        "DISAGG_CONFIG",
        "DISAGG_BASELINE_CONFIG",
        "DISAGG_EVAL_SUITES",
        "DISAGG_PERF_SUITES",
        "K3_EVAL_SUITES",
        "K3_PERF_SUITES",
        "K3_BASELINE_CONFIG",
    }
    env = {"PATH": "/usr/bin:/bin", "WORKLOAD_IMAGE": "example/img:test"}
    for name in expected:
        env[name] = f"val_{name}"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{common_sh}" && printf "%s\\n" "${{env_args[@]}}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    args = proc.stdout.splitlines()
    forwarded = {args[i + 1] for i in range(len(args) - 1) if args[i] == "--env"}
    assert expected <= forwarded


def test_kimi_k3_agentx_config_perf_suites_accepted_by_run_eval_flow(
    tmp_path, make_endpoint
):
    """kimi-k3-tp8-dp4-ep-agentx.sh declares PERF_SUITES valid for run_eval_flow.sh."""
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = {**_stub_env(tmp_path, endpoint.port), "K3_1P1D_ROLE": "decode"}

    # Omit --perf-suites so run_eval_flow.sh reads PERF_SUITES from the config.
    proc = subprocess.run(
        [
            "bash",
            str(_REPO_ROOT / "scripts" / "vllm" / "benchmarking" / "run_eval_flow.sh"),
            "--config",
            "kimi-k3-tp8-dp4-ep-agentx",
            "--base-url",
            endpoint.url,
            "--eval-suites",
            "none",
            "--results-dir",
            str(tmp_path / "flow_results"),
            "--skip-db-upload",
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, _output(proc)
    assert not (tmp_path / "vllm.args").exists()


@pytest.mark.parametrize("eval_suites", ["all", "mmlu_pro, gsm8k"])
def test_k3_client_pod_dedupes_gsm8k_for_all_and_whitespace_eval_suites(
    tmp_path, make_endpoint, eval_suites
):
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    env = _k3_env(
        tmp_path, endpoint, IX_DIR=_make_ix_dir(tmp_path), K3_EVAL_SUITES=eval_suites
    )

    proc = _run(_K3_CLIENT_POD, env)
    assert proc.returncode == 0, _output(proc)
    client_args = (tmp_path / "agentx_client.args").read_text().splitlines()
    idx = client_args.index("--gsm8k-limit")
    assert client_args[idx + 1] == "0"


def test_k3_client_pod_rejects_invalid_k3_perf_suites(tmp_path):
    proc = _run(
        _K3_CLIENT_POD,
        {
            "PATH": "/usr/bin:/bin",
            "WORKLOAD_NAME": "test-k3-bad-perf",
            "REPO_DIR": str(_REPO_ROOT),
            "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AGENTX_CHIPS": "32",
            "K3_PERF_SUITES": "agentx",
        },
        timeout=15,
    )
    assert proc.returncode == 2
    assert "unknown K3_PERF_SUITES item 'agentx'" in proc.stdout


def test_disagg_benchmark_uses_config_eval_suites_when_env_unset(
    tmp_path, make_endpoint
):
    """When DISAGG_EVAL_SUITES is unset, disagg_benchmark.sh omits --eval-suites."""
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")

    # Custom config declaring only mmlu_pro proves disagg_benchmark.sh does not
    # hardcode qwen3.5's suite list when DISAGG_EVAL_SUITES is unset.
    repo = tmp_path / "repo"
    (repo / "scripts" / "vllm" / "benchmarking" / "configs").mkdir(parents=True)
    run_flow = repo / "scripts" / "vllm" / "benchmarking" / "run_eval_flow.sh"
    run_flow.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
    )
    run_flow.chmod(run_flow.stat().st_mode | stat.S_IXUSR)
    env = _qwen_env(
        tmp_path,
        endpoint,
        REPO_DIR=str(repo),
        DISAGG_CONFIG="custom-1p1d",
        DISAGG_PERF_SUITES="bench_serve",
    )

    proc = _run(_DISAGG_BENCHMARK, env, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)
    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    assert "--eval-suites" not in flow_args
    assert "--config" in flow_args
    assert "custom-1p1d" in flow_args


_BQ_UPLOAD_GATE_CASES = [
    pytest.param(
        {
            "BQ_UPLOAD": "1",
            "BUILDKITE_BRANCH": "main",
            "BUILDKITE_PULL_REQUEST": "false",
        },
        True,
        id="main_non_pr_enabled",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "1",
            "BUILDKITE_BRANCH": "main",
        },
        True,
        id="main_pr_unset_enabled",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "1",
            "BUILDKITE_BRANCH": "main",
            "BUILDKITE_PULL_REQUEST": "42",
        },
        False,
        id="pr_skipped",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "1",
            "BUILDKITE_BRANCH": "feat/experiment",
            "BUILDKITE_PULL_REQUEST": "false",
        },
        False,
        id="non_main_branch_skipped",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "1",
        },
        True,
        id="branch_unset_manual_enabled",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "1",
            "BUILDKITE_PULL_REQUEST": "42",
        },
        False,
        id="branch_unset_pr_skipped",
    ),
    pytest.param(
        {
            "BQ_UPLOAD": "0",
            "BUILDKITE_BRANCH": "main",
            "BUILDKITE_PULL_REQUEST": "false",
        },
        False,
        id="bq_upload_zero_skipped",
    ),
    pytest.param(
        {
            "BUILDKITE_BRANCH": "main",
            "BUILDKITE_PULL_REQUEST": "false",
        },
        False,
        id="bq_upload_unset_skipped",
    ),
]


def _make_stub_repo_with_flow(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a stub REPO_DIR whose flow and parser scripts log argv."""
    repo = tmp_path / "stub_repo"
    bench_dir = repo / "scripts" / "vllm" / "benchmarking"
    bench_dir.mkdir(parents=True)
    (bench_dir / "configs").symlink_to(
        _REPO_ROOT / "scripts" / "vllm" / "benchmarking" / "configs"
    )
    run_flow = bench_dir / "run_eval_flow.sh"
    run_flow.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
    )
    run_flow.chmod(run_flow.stat().st_mode | stat.S_IXUSR)

    bk_scripts = repo / ".buildkite" / "scripts"
    bk_scripts.mkdir(parents=True)
    parser_stub = bk_scripts / "parse_gke_results.py"
    parser_stub.write_text(
        "import os, pathlib, sys\n"
        'log = pathlib.Path(os.environ["STUB_LOG_DIR"]) / "parse_gke_results.args"\n'
        'with log.open("a") as fh:\n'
        '    fh.write(" ".join(sys.argv[1:]) + "\\n")\n'
    )
    return repo


@pytest.mark.parametrize(("gate_env", "expect_upload"), _BQ_UPLOAD_GATE_CASES)
def test_disagg_benchmark_gates_bq_upload_for_eval_flow_and_cells(
    tmp_path, make_endpoint, gate_env, expect_upload
):
    """disagg_benchmark.sh uploads only for BQ_UPLOAD=1, non-PR, main/unset branch."""
    endpoint = make_endpoint(model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    repo = _make_stub_repo_with_flow(tmp_path)
    env = _qwen_env(
        tmp_path,
        endpoint,
        REPO_DIR=str(repo),
        **gate_env,
    )

    proc = _run(_DISAGG_BENCHMARK, env, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)

    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    parser_log = tmp_path / "parse_gke_results.args"
    if expect_upload:
        assert "--skip-db-upload" not in flow_args
        assert parser_log.exists()
        assert len(parser_log.read_text().splitlines()) > 0
    else:
        assert "--skip-db-upload" in flow_args
        assert not parser_log.exists()


@pytest.mark.parametrize(("gate_env", "expect_upload"), _BQ_UPLOAD_GATE_CASES)
def test_k3_agentx_client_pod_gates_bq_upload_for_eval_flow(
    tmp_path, make_endpoint, gate_env, expect_upload
):
    """k3_agentx_client_pod.sh uploads only for BQ_UPLOAD=1, non-PR, main/unset."""
    endpoint = make_endpoint(model_id="moonshotai/Kimi-K3")
    repo = _make_stub_repo_with_flow(tmp_path)
    env = _k3_env(
        tmp_path,
        endpoint,
        REPO_DIR=str(repo),
        IX_DIR=_make_ix_dir(tmp_path),
        AGENTX_SKIP_REPLAY="1",
        **gate_env,
    )

    proc = _run(_K3_CLIENT_POD, env, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)

    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    if expect_upload:
        assert "--skip-db-upload" not in flow_args
    else:
        assert "--skip-db-upload" in flow_args


def test_nightly_1p1d_steps_enable_bq_upload_and_manifests_default_off():
    """Nightly 1P1D steps opt into BQ_UPLOAD=1 while manifests default BQ_UPLOAD=0."""
    pipeline = yaml.safe_load(
        (_REPO_ROOT / ".buildkite" / "pipeline_perf.yml").read_text(encoding="utf-8")
    )
    steps_by_manifest = {}
    for group in pipeline["steps"]:
        for step in group.get("steps", []):
            for cmd in step.get("commands", []):
                for manifest in (
                    "qwen3.5-397b-1p1d.yaml",
                    "kimi-k3-agentx-1p1d.yaml",
                ):
                    if manifest in cmd:
                        steps_by_manifest[manifest] = step

    assert set(steps_by_manifest) == {
        "qwen3.5-397b-1p1d.yaml",
        "kimi-k3-agentx-1p1d.yaml",
    }
    for manifest, step in steps_by_manifest.items():
        assert step.get("env", {}).get("BQ_UPLOAD") == "1", (
            f"{manifest} nightly step must set BQ_UPLOAD=1"
        )

    manifest_dir = _REPO_ROOT / ".buildkite" / "kubernetes" / "manifests" / "workloads"
    for manifest_name, role_name in (
        ("qwen3.5-397b-1p1d.yaml", "benchmark"),
        ("kimi-k3-agentx-1p1d.yaml", "client"),
    ):
        manifest = yaml.safe_load((manifest_dir / manifest_name).read_text())
        jobs = {job["name"]: job for job in manifest["spec"]["replicatedJobs"]}
        container = jobs[role_name]["template"]["spec"]["template"]["spec"][
            "containers"
        ][0]
        env_map = {e["name"]: e.get("value") for e in container.get("env", [])}
        assert env_map.get("BQ_UPLOAD") == "0", manifest_name
        assert env_map.get("RUN_TYPE") == "KUBE_DISAGG", manifest_name

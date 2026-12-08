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

from __future__ import annotations

import json
import pathlib
import socket
import stat
import subprocess
from typing import Any

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DISAGG_BENCHMARK = _REPO_ROOT / ".buildkite" / "kubernetes" / "disagg_benchmark.sh"
_DISAGG_ENGINE = _REPO_ROOT / ".buildkite" / "kubernetes" / "disagg_engine.sh"
_DISAGG_PROXY_LIB = _REPO_ROOT / ".buildkite" / "kubernetes" / "disagg_proxy_lib.sh"
_K3_1P1D = _REPO_ROOT / ".buildkite" / "kubernetes" / "k3_1p1d.sh"
_K3_CLIENT_POD = _REPO_ROOT / ".buildkite" / "kubernetes" / "k3_agentx_client_pod.sh"
_QWEN_1P1D_CONFIG = (
    _REPO_ROOT
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "configs"
    / "qwen3.5-397b-fp8-1p1d.sh"
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_endpoint(
    make_gateway: Any,
    prefix: str = "",
    model_id: str = "moonshotai/Kimi-K3",
) -> Any:
    return make_gateway(prefix, [model_id], max_model_len=65536)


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

class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 32
    daemon_threads = True

Server(("127.0.0.1", port), Proxy).serve_forever()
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
    bin_dir.mkdir(exist_ok=True)
    _install_disagg_stubs(bin_dir, endpoint_port)
    fake_site = tmp_path / "site"
    (fake_site / "vllm").mkdir(parents=True, exist_ok=True)
    (fake_site / "vllm" / "__init__.py").write_text("")
    return {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "PYTHONPATH": str(fake_site),
        "STUB_LOG_DIR": str(tmp_path),
        "LM_EVAL_REQUEST_CACHE_ROOT": str(tmp_path / "cache"),
    }


def _qwen_call(
    tmp_path: pathlib.Path,
    endpoint: Any,
    *,
    repo_dir: pathlib.Path = _REPO_ROOT,
    proxy_port: int | None = None,
    **extra_env: str,
) -> tuple[list[str], dict[str, str], int]:
    """Return ``(cli_args, env, proxy_port)`` for ``disagg_benchmark.sh``."""
    port = _free_port() if proxy_port is None else proxy_port
    env = _stub_env(tmp_path, endpoint.port)
    env.update(
        WORKLOAD_NAME="test-1p1d",
        ARTIFACTS_DIR=str(tmp_path / "artifacts"),
    )
    env.update(extra_env)
    args = [
        f"--repo-dir={repo_dir}",
        "--prefill-host=127.0.0.1",
        "--decode-host=127.0.0.1",
        f"--engine-port={endpoint.port}",
        f"--proxy-port={port}",
        f"--benchmark-results-dir={tmp_path / 'bench_cells'}",
    ]
    return args, env, port


def _k3_call(
    tmp_path: pathlib.Path,
    endpoint: Any,
    *,
    repo_dir: pathlib.Path = _REPO_ROOT,
    ix_dir: str | None = None,
    proxy_port: int | None = None,
    **extra_env: str,
) -> tuple[list[str], dict[str, str], int]:
    """Return ``(cli_args, env, proxy_port)`` for ``k3_agentx_client_pod.sh``."""
    port = _free_port() if proxy_port is None else proxy_port
    env = _stub_env(tmp_path, endpoint.port)
    env.update(
        WORKLOAD_NAME="test-1p1d",
        ARTIFACTS_DIR=str(tmp_path / "artifacts"),
        AGENTX_CHIPS="32",
    )
    env.update(extra_env)
    args = [
        f"--repo-dir={repo_dir}",
        "--prefill-host=127.0.0.1",
        "--decode-host=127.0.0.1",
        f"--engine-port={endpoint.port}",
        f"--proxy-port={port}",
    ]
    if ix_dir is not None:
        args.append(f"--ix-dir={ix_dir}")
    return args, env, port


_LOG_ARGS = 'printf "%s\\n" "$@" >> "$STUB_LOG_DIR/{name}.args"'


def _make_ix_dir(tmp_path: pathlib.Path, agentx_client: str | None = None) -> str:
    """Return an --ix-dir with the real sweep_lib.sh and stubs of both clients."""
    ix_dir = tmp_path / "ix"
    ix_dir.mkdir(exist_ok=True)
    sweep_link = ix_dir / "sweep_lib.sh"
    if not sweep_link.exists():
        sweep_link.symlink_to(
            _REPO_ROOT
            / "scripts"
            / "vllm"
            / "benchmark"
            / "inferencex"
            / "sweep_lib.sh"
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
    args: list[str] | tuple[str, ...] = (),
    cwd: pathlib.Path = _REPO_ROOT,
    timeout: float = 30,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _output(proc: subprocess.CompletedProcess) -> str:
    return f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_qwen35_disagg_benchmark_starts_vllm_router_and_runs_eval_flow(
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    args, env, _ = _qwen_call(tmp_path, endpoint)

    proc = _run(_DISAGG_BENCHMARK, env, args)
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
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, _ = _k3_call(
        tmp_path, endpoint, ix_dir=_make_ix_dir(tmp_path), AGENTX_SKIP_REPLAY="1"
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)

    # Default proxy in kimi-k3-tp8-dp4-ep-agentx.sh is vllm-router.
    router_args = (tmp_path / "vllm-router.args").read_text().splitlines()
    assert "--vllm-pd-disaggregation" in router_args

    eval_dir = tmp_path / "artifacts" / "kimi-k3-tp8-dp4-ep-agentx"
    assert (eval_dir / "results_mmlu_pro.json").exists()
    assert (eval_dir / "eval_check_mmlu_pro.md").exists()
    assert not (eval_dir / "results_json_schema.json").exists()


def test_qwen35_disagg_benchmark_perf_suites_delegates_to_run_eval_flow(
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    args, env, proxy_port = _qwen_call(
        tmp_path, endpoint, DISAGG_PERF_SUITES="bench_serve", DISAGG_EVAL_SUITES="none"
    )

    proc = _run(_DISAGG_BENCHMARK, env, args)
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
    assert f"http://127.0.0.1:{proxy_port}" in vllm_args


def test_disagg_benchmark_rejects_empty_eval_suites_before_the_cells(
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    args, env, _ = _qwen_call(tmp_path, endpoint, DISAGG_EVAL_SUITES=" ")

    proc = _run(_DISAGG_BENCHMARK, env, args)
    assert proc.returncode == 2
    assert "DISAGG_EVAL_SUITES cannot be empty" in proc.stderr
    assert not (tmp_path / "vllm-router.args").exists()
    assert not (tmp_path / "vllm.args").exists()


_PROBE_AGENTX_CLIENT = """printf '%s\\n' "$@" >> "$STUB_LOG_DIR/agentx_client.args"
res=""
gsm8k_limit=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --results-dir) res="$2"; shift 2 ;;
        --gsm8k-limit) gsm8k_limit="$2"; shift 2 ;;
        *) shift ;;
    esac
done
if [ "$gsm8k_limit" != "0" ]; then
    mkdir -p "$res/gsm8k_c4/model"
    cat > "$res/gsm8k_c4/model/results_1.json" << 'JSON'
{"results": {"gsm8k": {"exact_match,flexible-extract": 0.94}}}
JSON
fi"""


def test_k3_client_pod_records_the_replay_gsm8k_probe_once(tmp_path, make_gateway):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        ix_dir=_make_ix_dir(tmp_path, agentx_client=_PROBE_AGENTX_CLIENT),
    )

    # agentx_client.sh runs GSM8K once (copied to results_gsm8k.json) and
    # run_eval_flow.sh runs only mmlu_pro, never gsm8k a second time.
    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)
    client_args = (tmp_path / "agentx_client.args").read_text().splitlines()
    assert "--gsm8k-limit" not in client_args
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
    tmp_path, make_gateway, switches
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, _ = _k3_call(
        tmp_path, endpoint, ix_dir=_make_ix_dir(tmp_path), **switches
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)
    assert "running run_eval_flow.sh" not in proc.stdout
    assert not (tmp_path / "lm_eval.args").exists()


def test_k3_client_pod_runs_post_eval_when_replay_is_skipped(tmp_path, make_gateway):
    """Skipping the AgentX replay still runs post-eval when AGENTX_SKIP_POST_EVAL!=1."""
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        ix_dir=_make_ix_dir(tmp_path, agentx_client="exit 99"),
        AGENTX_SKIP_REPLAY="1",
        K3_EVAL_SUITES="none",
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)
    post_args = (tmp_path / "agentx_eval_client.args").read_text().splitlines()
    assert "--suites" in post_args
    assert "kimi_tool_call_schema_full" in post_args


def test_qwen35_disagg_benchmark_resolves_relative_artifacts_dir(
    tmp_path, make_gateway
):
    """Relative ARTIFACTS_DIR resolves against caller cwd before cd REPO_DIR."""
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    caller_cwd = tmp_path / "caller_dir"
    caller_cwd.mkdir()
    args, env, _ = _qwen_call(
        tmp_path,
        endpoint,
        ARTIFACTS_DIR="rel_artifacts",
        DISAGG_PERF_SUITES="bench_serve",
        DISAGG_EVAL_SUITES="mmlu_pro",
    )

    proc = _run(_DISAGG_BENCHMARK, env, args, cwd=caller_cwd)
    assert proc.returncode == 0, _output(proc)
    resolved = caller_cwd / "rel_artifacts"
    assert (resolved / "proxy.log").exists()
    assert (resolved / "qwen3.5-397b-fp8-1p1d" / "results_mmlu_pro.json").exists()
    assert not (_REPO_ROOT / "rel_artifacts").exists()


def test_common_sh_forwards_only_active_1p1d_proxy_env_vars():
    common_sh = _REPO_ROOT / ".buildkite" / "kubernetes" / "common.sh"
    expected = {"AGENTX_PROXY", "DISAGG_PROXY"}
    unused_overrides = {
        "AGENTX_SKIP_REPLAY",
        "DISAGG_CONFIG",
        "DISAGG_BASELINE_CONFIG",
        "DISAGG_EVAL_SUITES",
        "DISAGG_PERF_SUITES",
        "K3_EVAL_SUITES",
        "K3_PERF_SUITES",
        "K3_BASELINE_CONFIG",
    }
    env = {"PATH": "/usr/bin:/bin", "WORKLOAD_IMAGE": "example/img:test"}
    for name in expected | unused_overrides:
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
    assert unused_overrides.isdisjoint(forwarded)


def test_kimi_k3_agentx_config_perf_suites_accepted_by_run_eval_flow(
    tmp_path, make_gateway
):
    """kimi-k3-tp8-dp4-ep-agentx.sh declares PERF_SUITES valid for run_eval_flow.sh."""
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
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
    tmp_path, make_gateway, eval_suites
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        ix_dir=_make_ix_dir(tmp_path, agentx_client=_PROBE_AGENTX_CLIENT),
        K3_EVAL_SUITES=eval_suites,
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)
    client_args = (tmp_path / "agentx_client.args").read_text().splitlines()
    idx = client_args.index("--gsm8k-limit")
    assert client_args[idx + 1] == "0"
    assert not (
        tmp_path / "artifacts" / "k3-agentx-1p1d" / "results_gsm8k.json"
    ).exists()


def test_k3_client_pod_rejects_invalid_k3_perf_suites(tmp_path):
    proc = _run(
        _K3_CLIENT_POD,
        {
            "PATH": "/usr/bin:/bin",
            "WORKLOAD_NAME": "test-k3-bad-perf",
            "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AGENTX_CHIPS": "32",
            "K3_PERF_SUITES": "agentx",
        },
        args=[f"--repo-dir={_REPO_ROOT}"],
        timeout=15,
    )
    assert proc.returncode == 2
    assert "unknown K3_PERF_SUITES item 'agentx'" in proc.stderr


def test_disagg_benchmark_uses_config_eval_suites_when_env_unset(
    tmp_path, make_gateway
):
    """When DISAGG_EVAL_SUITES is unset, disagg_benchmark.sh omits --eval-suites."""
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")

    # Custom config declaring only mmlu_pro proves disagg_benchmark.sh does not
    # hardcode qwen3.5's suite list when DISAGG_EVAL_SUITES is unset.
    repo = tmp_path / "repo"
    (repo / "scripts" / "vllm" / "benchmarking" / "configs").mkdir(parents=True)
    run_flow = repo / "scripts" / "vllm" / "benchmarking" / "run_eval_flow.sh"
    run_flow.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
    )
    run_flow.chmod(run_flow.stat().st_mode | stat.S_IXUSR)
    args, env, _ = _qwen_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        DISAGG_CONFIG="custom-1p1d",
        DISAGG_PERF_SUITES="bench_serve",
    )

    proc = _run(_DISAGG_BENCHMARK, env, args, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)
    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    assert "--eval-suites" not in flow_args
    assert "--config" in flow_args
    assert "custom-1p1d" in flow_args


def _write_toy_proxy_stub(
    repo: pathlib.Path, log_dir: pathlib.Path, endpoint_port: int
) -> None:
    """Install a stub examples/disagg/toy_proxy_server.py under a temp repo dir."""
    toy_proxy = repo / "examples" / "disagg" / "toy_proxy_server.py"
    toy_proxy.parent.mkdir(parents=True, exist_ok=True)
    toy_proxy.write_text(
        f"""#!/usr/bin/env python3
import http.server, pathlib, sys, urllib.request

log_dir = pathlib.Path({str(log_dir)!r})
(log_dir / "toy_proxy.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
upstream = "http://127.0.0.1:{endpoint_port}"
print("toy proxy stub listening on", port, flush=True)


class Proxy(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        with (log_dir / "toy_proxy.paths").open("a") as fh:
            fh.write(self.path + "\\n")
        if self.path == "/healthcheck":
            body = b'{{"status":"ok"}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        with urllib.request.urlopen(upstream + self.path) as r:
            body = r.read()
            self.send_response(r.status)
            ctype = r.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 32
    daemon_threads = True


Server(("127.0.0.1", port), Proxy).serve_forever()
"""
    )
    toy_proxy.chmod(toy_proxy.stat().st_mode | stat.S_IXUSR)


@pytest.mark.parametrize("proxy_kind", ["router", "toy"])
def test_disagg_benchmark_proxy_selection_and_proxy_kind_flag(
    tmp_path, make_gateway, proxy_kind
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    repo = tmp_path / "repo"
    _write_toy_proxy_stub(repo, tmp_path, endpoint.port)

    parser_stub = repo / ".buildkite" / "scripts" / "parse_gke_results.py"
    parser_stub.parent.mkdir(parents=True, exist_ok=True)
    parser_stub.write_text(
        "import json, os, pathlib, sys\n"
        'with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / '
        '"parse_gke.calls.jsonl").open("a") as fh:\n'
        '    fh.write(json.dumps({"argv": sys.argv[1:], '
        '"env_proxy_kind": os.environ.get("DISAGG_PROXY_KIND")}) + "\\n")\n'
    )

    run_flow = repo / "scripts" / "vllm" / "benchmarking" / "run_eval_flow.sh"
    run_flow.parent.mkdir(parents=True, exist_ok=True)
    run_flow.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
    )
    run_flow.chmod(run_flow.stat().st_mode | stat.S_IXUSR)

    args, env, proxy_port = _qwen_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        DISAGG_PROXY=proxy_kind,
        DISAGG_EVAL_SUITES="mmlu_pro",
        BQ_UPLOAD="1",
    )

    proc = _run(_DISAGG_BENCHMARK, env, args, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)
    assert f"Running unified evaluation flow against {proxy_kind} proxy" in proc.stdout

    calls = [
        json.loads(line)
        for line in (tmp_path / "parse_gke.calls.jsonl").read_text().splitlines()
    ]
    assert calls
    assert all(f"--proxy-kind={proxy_kind}" in call["argv"] for call in calls)
    assert all(call["env_proxy_kind"] is None for call in calls)

    if proxy_kind == "toy":
        toy_args = (tmp_path / "toy_proxy.args").read_text().splitlines()
        assert toy_args == [
            "--host",
            "0.0.0.0",
            "--port",
            str(proxy_port),
            "--prefiller-hosts",
            "127.0.0.1",
            "--prefiller-ports",
            str(endpoint.port),
            "--decoder-hosts",
            "127.0.0.1",
            "--decoder-ports",
            str(endpoint.port),
        ]
        assert not (tmp_path / "vllm-router.args").exists()
        assert "/healthcheck" in (tmp_path / "toy_proxy.paths").read_text().splitlines()
        assert (
            "toy proxy stub listening"
            in (tmp_path / "artifacts" / "proxy.log").read_text()
        )
    else:
        assert (tmp_path / "vllm-router.args").exists()
        assert not (tmp_path / "toy_proxy.args").exists()


def test_disagg_benchmark_rejects_invalid_proxy_before_starting_anything(
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    args, env, _ = _qwen_call(tmp_path, endpoint, DISAGG_PROXY="bogus")

    proc = _run(_DISAGG_BENCHMARK, env, args)
    assert proc.returncode == 2
    assert "DISAGG_PROXY must be 'router' or 'toy', got 'bogus'" in proc.stderr
    assert not (tmp_path / "vllm-router.args").exists()
    assert not (tmp_path / "toy_proxy.args").exists()
    assert not (tmp_path / "vllm.args").exists()


@pytest.mark.parametrize("bad_perf", ["", " ", ",", "agentx"])
def test_disagg_benchmark_rejects_invalid_perf_suites_up_front(
    tmp_path, make_gateway, bad_perf
):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    args, env, _ = _qwen_call(tmp_path, endpoint, DISAGG_PERF_SUITES=bad_perf)

    proc = _run(_DISAGG_BENCHMARK, env, args)
    assert proc.returncode == 2
    assert "DISAGG_PERF_SUITES" in proc.stderr
    assert not (tmp_path / "vllm-router.args").exists()
    assert not (tmp_path / "vllm.args").exists()


def test_k3_client_pod_perf_suites_replaces_replay_with_bench_serve(
    tmp_path, make_gateway
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    args, env, proxy_port = _k3_call(
        tmp_path,
        endpoint,
        ix_dir=_make_ix_dir(tmp_path),
        K3_PERF_SUITES="bench_serve",
        K3_EVAL_SUITES="none",
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == 0, _output(proc)
    assert not (tmp_path / "agentx_client.args").exists()
    assert "=== Checking Perf Regression ===" not in proc.stdout
    vllm_args = (tmp_path / "vllm.args").read_text().splitlines()
    assert "--base-url" in vllm_args
    assert f"http://127.0.0.1:{proxy_port}" in vllm_args


def _make_stub_flow_repo(tmp_path: pathlib.Path, flow_rc: int) -> pathlib.Path:
    repo = tmp_path / "repo"
    bench_dir = repo / "scripts" / "vllm" / "benchmarking"
    bench_dir.mkdir(parents=True)
    (bench_dir / "configs").symlink_to(
        _REPO_ROOT / "scripts" / "vllm" / "benchmarking" / "configs"
    )
    run_flow = bench_dir / "run_eval_flow.sh"
    run_flow.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
        f"exit {flow_rc}\n"
    )
    run_flow.chmod(run_flow.stat().st_mode | stat.S_IXUSR)
    return repo


@pytest.mark.parametrize("flow_rc", [0, 7])
def test_k3_eval_job_runs_eval_flow_and_propagates_failure(
    tmp_path, make_gateway, flow_rc
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    repo = _make_stub_flow_repo(tmp_path, flow_rc)
    args, env, proxy_port = _k3_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        ix_dir=_make_ix_dir(tmp_path),
        AGENTX_EVAL_JOB="1",
        K3_EVAL_SUITES="mmlu_pro",
    )

    proc = _run(_K3_CLIENT_POD, env, args)
    assert proc.returncode == flow_rc, _output(proc)
    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    assert "--eval-suites" in flow_args
    assert flow_args[flow_args.index("--eval-suites") + 1] == "mmlu_pro"
    assert flow_args[flow_args.index("--perf-suites") + 1] == "none"
    assert (
        flow_args[flow_args.index("--base-url") + 1] == f"http://127.0.0.1:{proxy_port}"
    )


def test_disagg_benchmark_propagates_run_eval_flow_failure(tmp_path, make_gateway):
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    repo = _make_stub_flow_repo(tmp_path, flow_rc=7)
    args, env, _ = _qwen_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        DISAGG_PERF_SUITES="bench_serve",
        DISAGG_EVAL_SUITES="mmlu_pro",
    )

    proc = _run(_DISAGG_BENCHMARK, env, args, cwd=tmp_path)
    assert proc.returncode == 7, _output(proc)


def test_k3_replay_job_propagates_run_eval_flow_failure(tmp_path, make_gateway):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    repo = _make_stub_flow_repo(tmp_path, flow_rc=7)
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        ix_dir=_make_ix_dir(tmp_path),
        AGENTX_SKIP_REPLAY="1",
        K3_EVAL_SUITES="mmlu_pro",
    )

    proc = _run(_K3_CLIENT_POD, env, args, cwd=tmp_path)
    assert proc.returncode == 7, _output(proc)


@pytest.mark.parametrize("script_kind", ["disagg_benchmark", "k3_client_pod"])
def test_client_scripts_fail_when_vllm_router_exits_1(
    tmp_path, make_gateway, script_kind
):
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    if script_kind == "disagg_benchmark":
        args, env, _ = _qwen_call(tmp_path, endpoint, DISAGG_PERF_SUITES="bench_serve")
        script = _DISAGG_BENCHMARK
    else:
        args, env, _ = _k3_call(
            tmp_path, endpoint, ix_dir=_make_ix_dir(tmp_path), AGENTX_SKIP_REPLAY="1"
        )
        script = _K3_CLIENT_POD

    router_stub = tmp_path / "bin" / "vllm-router"
    router_stub.write_text("#!/bin/bash\necho 'simulated router crash' >&2\nexit 1\n")
    router_stub.chmod(router_stub.stat().st_mode | stat.S_IXUSR)

    proc = _run(script, env, args)
    assert proc.returncode == 1, _output(proc)
    assert "router proxy" in proc.stderr
    assert "exited before becoming healthy" in proc.stderr
    assert "simulated router crash" in proc.stderr


def test_start_disagg_proxy_times_out_by_seconds_deadline(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # vllm-router stays alive without ever listening on proxy_port.
    router_stub = bin_dir / "vllm-router"
    router_stub.write_text(
        "#!/bin/bash\necho 'router still starting'\nexec /bin/sleep 30\n"
    )
    router_stub.chmod(router_stub.stat().st_mode | stat.S_IXUSR)
    # No-op sleep ensures the deadline is governed by SECONDS, not retry count.
    sleep_stub = bin_dir / "sleep"
    sleep_stub.write_text("#!/bin/bash\nexit 0\n")
    sleep_stub.chmod(sleep_stub.stat().st_mode | stat.S_IXUSR)

    proxy_port = _free_port()
    proxy_log = tmp_path / "proxy.log"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_DISAGG_PROXY_LIB}" && '
            f'start_disagg_proxy router "{_REPO_ROOT}" 127.0.0.1 127.0.0.1 '
            f'8000 "{proxy_port}" "{proxy_log}" 1',
        ],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 1, _output(proc)
    assert f"did not become healthy on port {proxy_port} within 1s" in proc.stderr
    assert "router still starting" in proc.stderr


def test_k3_client_pod_agentx_proxy_env_overrides_config_assignment(
    tmp_path, make_gateway
):
    """Caller AGENTX_PROXY=toy beats a config that sets AGENTX_PROXY=router."""
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    repo = tmp_path / "repo"
    cfg_dir = repo / "scripts" / "vllm" / "benchmarking" / "configs"
    cfg_dir.mkdir(parents=True)
    # Mirrors kimi-k3-megakernel/recipe-base.sh:161 unconditional assignment.
    (cfg_dir / "k3-router-cfg.sh").write_text(
        "TENSOR_PARALLELISM=8\n"
        "DATA_PARALLELISM=4\n"
        "ENABLE_EP=true\n"
        "MAX_NUM_SEQS=64\n"
        "AGENTX_CONC_LIST='4'\n"
        "AGENTX_MODEL_PREFIX=kimik3\n"
        "AGENTX_PRECISION=fp4\n"
        "AGENTX_PROXY=router\n"
    )
    _write_toy_proxy_stub(repo, tmp_path, endpoint.port)
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        ix_dir=_make_ix_dir(tmp_path),
        K3_PD_CONFIG="k3-router-cfg",
        AGENTX_PROXY="toy",
        AGENTX_SKIP_REPLAY="1",
        K3_EVAL_SUITES="none",
    )

    proc = _run(_K3_CLIENT_POD, env, args, cwd=tmp_path)
    assert proc.returncode == 0, _output(proc)
    assert (tmp_path / "toy_proxy.args").exists()
    assert not (tmp_path / "vllm-router.args").exists()
    assert "starting the toy proxy on port" in proc.stdout

    bad_args, bad_env, _ = _k3_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        ix_dir=_make_ix_dir(tmp_path),
        K3_PD_CONFIG="k3-router-cfg",
        AGENTX_PROXY="bogus",
    )
    bad_proc = _run(_K3_CLIENT_POD, bad_env, bad_args, cwd=tmp_path)
    assert bad_proc.returncode == 2
    assert "AGENTX_PROXY='bogus'" in bad_proc.stdout


def test_qwen35_1p1d_config_matches_disagg_engine_flags(tmp_path):
    """qwen3.5-397b-fp8-1p1d.sh stays aligned with disagg_engine.sh's flags."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    vllm_stub = bin_dir / "vllm"
    vllm_stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    vllm_stub.chmod(vllm_stub.stat().st_mode | stat.S_IXUSR)

    def _engine_flags(role: str) -> dict[str, str]:
        proc = subprocess.run(
            ["bash", str(_DISAGG_ENGINE), role],
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "POD_IP": "127.0.0.1"},
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        flags: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("--") and "=" in line:
                k, v = line.split("=", 1)
                flags[k] = v
        return flags

    decode_flags = _engine_flags("decode")
    prefill_flags = _engine_flags("prefill")

    cfg_proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_QWEN_1P1D_CONFIG}" && '
            'printf "%s\\t%s\\n" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS"',
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    cfg_max_model_len, cfg_max_num_seqs = cfg_proc.stdout.strip().split("\t")
    assert cfg_max_model_len == decode_flags["--max-model-len"]
    assert cfg_max_model_len == prefill_flags["--max-model-len"]
    assert cfg_max_num_seqs == decode_flags["--max-num-seqs"]


def test_k3_1p1d_delegates_toy_proxy_startup_to_shared_helper():
    text = _K3_1P1D.read_text()
    assert 'source "${HERE}/disagg_proxy_lib.sh"' in text
    assert 'start_disagg_proxy toy "$REPO_DIR"' in text
    assert "examples/disagg/toy_proxy_server.py" not in text


@pytest.mark.parametrize("bad_eval", ["", " ", " , "])
def test_k3_client_pod_rejects_empty_eval_suites_up_front(tmp_path, bad_eval):
    proc = _run(
        _K3_CLIENT_POD,
        {
            "PATH": "/usr/bin:/bin",
            "WORKLOAD_NAME": "test-k3-bad-eval",
            "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AGENTX_CHIPS": "32",
            "K3_EVAL_SUITES": bad_eval,
        },
        args=[f"--repo-dir={_REPO_ROOT}"],
        timeout=15,
    )
    assert proc.returncode == 2
    assert "K3_EVAL_SUITES cannot be empty" in proc.stdout


def test_k3_client_pod_rejects_perf_suites_in_eval_job(tmp_path):
    proc = _run(
        _K3_CLIENT_POD,
        {
            "PATH": "/usr/bin:/bin",
            "WORKLOAD_NAME": "test-k3-eval-perf",
            "ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AGENTX_CHIPS": "32",
            "AGENTX_EVAL_JOB": "1",
            "K3_PERF_SUITES": "bench_serve",
        },
        args=[f"--repo-dir={_REPO_ROOT}"],
        timeout=15,
    )
    assert proc.returncode == 2
    assert "not allowed when AGENTX_EVAL_JOB=1" in proc.stdout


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
    """Create a stub repo dir whose flow and parser scripts log argv."""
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
    tmp_path, make_gateway, gate_env, expect_upload
):
    """disagg_benchmark.sh uploads only for BQ_UPLOAD=1, non-PR, main/unset branch."""
    endpoint = _make_endpoint(make_gateway, model_id="Qwen/Qwen3.5-397B-A17B-FP8")
    repo = _make_stub_repo_with_flow(tmp_path)
    args, env, _ = _qwen_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        **gate_env,
    )

    proc = _run(_DISAGG_BENCHMARK, env, args, cwd=tmp_path)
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
    tmp_path, make_gateway, gate_env, expect_upload
):
    """k3_agentx_client_pod.sh uploads only for BQ_UPLOAD=1, non-PR, main/unset."""
    endpoint = _make_endpoint(make_gateway, model_id="moonshotai/Kimi-K3")
    repo = _make_stub_repo_with_flow(tmp_path)
    args, env, _ = _k3_call(
        tmp_path,
        endpoint,
        repo_dir=repo,
        ix_dir=_make_ix_dir(tmp_path),
        AGENTX_SKIP_REPLAY="1",
        **gate_env,
    )

    proc = _run(_K3_CLIENT_POD, env, args, cwd=tmp_path)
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

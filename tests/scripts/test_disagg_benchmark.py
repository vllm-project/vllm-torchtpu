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
"""Tests for `.buildkite/kubernetes/disagg_benchmark.sh`.

Covers argument validation (`--check-args`), manifest flag compatibility,
default pod host/port wiring, vllm-router startup and health monitoring, cell
publishing order, and the accuracy suites that run through the router after the
cells (the real run_eval_flow.sh, or a stub that records its arguments).
"""

import json
import pathlib
import re
import shutil
import socket
import subprocess
import sys

import pytest
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from command_stubs import read_calls, write_stub

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / ".buildkite"
    / "kubernetes"
    / "disagg_benchmark.sh"
)
_MANIFEST = _SCRIPT.parent / "manifests" / "workloads" / "qwen3.5-397b-1p1d.yaml"
_REPO = _SCRIPT.parents[2]
_CONFIG = _REPO / "scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-1p1d.sh"
_BASH = shutil.which("bash")
_CURL = shutil.which("curl")


def _check_args(tmp_path, *args) -> tuple[int, str]:
    proc = subprocess.run(
        [_BASH, str(_SCRIPT), *args, "--check-args"],
        env={"PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _publish_output(*chip_args) -> str:
    """What --check-args prints: the command publish_result runs for a cell,
    one argument per line, with placeholders for the file and record id."""
    argv = [
        "python3",
        "/workspace/vllm-torchtpu/.buildkite/scripts/parse_gke_results.py",
        "RESULT_FILE",
        "RECORD_ID",
        *chip_args,
        "--proxy-kind=router",
    ]
    return "Arguments are valid; each cell is published with:\n" + "".join(
        f"{arg}\n" for arg in argv
    )


@pytest.mark.parametrize(
    ("args", "forwarded"),
    [
        ([], []),
        (
            ["--prefill-chips=4", "--decode-chips=4"],
            ["--prefill-chips=4", "--decode-chips=4"],
        ),
        (
            ["--decode-chips=2", "--prefill-chips=16"],
            ["--prefill-chips=16", "--decode-chips=2"],
        ),
    ],
)
def test_chip_flags_are_both_absent_or_both_positive_integers(
    tmp_path, args, forwarded
):
    assert _check_args(tmp_path, *args) == (0, _publish_output(*forwarded))


def test_the_manifest_runs_the_script_with_arguments_it_accepts(tmp_path):
    """The manifest starts the script only once both engines are Ready, so a
    flag the script rejects has to fail here to fail before the engines start."""
    manifest = yaml.safe_load(_MANIFEST.read_text())
    jobs = {job["name"]: job for job in manifest["spec"]["replicatedJobs"]}
    pod_spec = jobs["benchmark"]["template"]["spec"]["template"]["spec"]
    command = pod_spec["containers"][0]["command"]

    returncode, output = _check_args(tmp_path, *command[2:])

    assert returncode == 0, output


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (
            ["--prefill-chips=4"],
            "ERROR: --prefill-chips and --decode-chips go together: "
            "both engines serve the run.",
        ),
        (
            ["--decode-chips=4"],
            "ERROR: --prefill-chips and --decode-chips go together: "
            "both engines serve the run.",
        ),
        (
            ["--prefill-chips=0", "--decode-chips=4"],
            "ERROR: --prefill-chips must be a positive integer, got '0'",
        ),
        (
            ["--prefill-chips=4", "--decode-chips=-4"],
            "ERROR: --decode-chips must be a positive integer, got '-4'",
        ),
        (
            ["--prefill-chips=four", "--decode-chips=4"],
            "ERROR: --prefill-chips must be a positive integer, got 'four'",
        ),
        (
            ["--prefill-chips=4", "--decode-chips="],
            "ERROR: --decode-chips must be a positive integer, got ''",
        ),
        (["--chips=8"], "ERROR: unknown argument: --chips=8"),
    ],
)
def test_a_chip_count_the_parser_would_reject_fails_before_startup(
    tmp_path, args, error
):
    assert _check_args(tmp_path, *args) == (1, f"{error}\n")


# Every cell, in the order the script runs them: (label, concurrency, input
# length, output length, prompts).
_CELLS = [
    ("pd_disagg_decode_smoke_c8_i8192_o32", 8, 8192, 32, 8),
    *[
        (f"pd_disagg_prefill_c{c}_i8192_o1", c, 8192, 1, 512)
        for c in (8, 16, 32, 64, 128, 256)
    ],
    *[(f"pd_disagg_ttft_c1_i{i}_o1", 1, i, 1, 16) for i in (8192, 16384, 32768, 65536)],
    *[
        (f"pd_disagg_decode_round{r}_c8_i8192_o1024", 8, 8192, 1024, 8)
        for r in (1, 2, 3)
    ],
    *[
        (f"pd_disagg_decode_daily_round{r}_c256_i65536_o1024", 256, 65536, 1024, 256)
        for r in (1, 2, 3)
    ],
]

# Stays up until the script that started it exits. With start_new_session=True
# on the bash process, os.getpgrp() equals bash's PID, so reparenting breaks the
# loop even if bash exits before this interpreter starts.
_ROUTER_IDLE = """\
import time
while os.getppid() == os.getpgrp():
    time.sleep(0.1)
"""
# Records its pid, forwards every request on --port to the decode engine, and
# stays up as _ROUTER_IDLE does.
_ROUTER_UP = (
    """\
import http.server, threading, urllib.request
pid_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("vllm-router.pid")
pid_file.write_text(str(os.getpid()))
upstream = args[args.index("--decode") + 1]
class Router(http.server.BaseHTTPRequestHandler):
    def _forward(self, data=None):
        req = urllib.request.Request(
            upstream + self.path, data=data, method=self.command,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            status, body = r.status, r.read()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self._forward()
    def do_POST(self):
        self._forward(self.rfile.read(int(self.headers["Content-Length"])))
    def log_message(self, *_):
        pass
class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32
port = int(args[args.index("--port") + 1])
server = Server(("127.0.0.1", port), Router)
threading.Thread(target=server.serve_forever, daemon=True).start()
"""
    + _ROUTER_IDLE
)
_ROUTER_DIES = """\
sys.exit(1)
"""
# Writes a cell whose requests all completed.
_WRITE_RESULT = """\
out = next(a for a in args if a.startswith("--result-file="))
pathlib.Path(out.split("=", 1)[1]).write_text('{"completed": 8, "failed": 0}\\n')
"""
# Also records the sys.prefix of the python3 that the run's PATH resolves.
_RECORD_PYTHON3 = (
    _WRITE_RESULT
    + """\
import subprocess
probe = subprocess.run(
    ["python3", "-c", "import sys; print(sys.prefix)"],
    capture_output=True, text=True, check=True,
)
prefix_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("python3.prefix")
with prefix_file.open("a") as f:
    f.write(probe.stdout)
"""
)
# Kills the router during the first cell.
_KILL_ROUTER = """\
import signal
pid_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("vllm-router.pid")
os.kill(int(pid_file.read_text()), signal.SIGKILL)
pid_file.unlink()
"""
# Records where it ran, for the relative upload of $ARTIFACTS_DIR.
_RECORD_CWD = """\
cwd_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("buildkite.cwd")
with cwd_file.open("a") as f:
    f.write(os.getcwd() + "\\n")
"""
# Writes a passing mmlu_pro result where run_eval_flow.sh asks for it.
_LM_EVAL = """\
task = args[args.index("--tasks") + 1]
out = pathlib.Path(args[args.index("--output_path") + 1])
metrics = {
    "exact_match,custom-extract": 0.84,
    "exact_match_stderr,custom-extract": 0.01,
}
(out / f"results_{task}.json").write_text(json.dumps({"results": {task: metrics}}))
"""
# Stands in for run_eval_flow.sh, which the script runs with bash: hands its
# arguments to the recording stub run_eval_flow and exits {rc}.
_FLOW = '#!/bin/sh\nrun_eval_flow "$@"\nexit {rc}\n'


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _stub_path(bin_dir: pathlib.Path) -> str:
    """PATH for a run: the stubs first, then the test interpreter's directory,
    then the real curl's directory. The interpreter's own directory, unlike a
    python3 symlink elsewhere, keeps its virtual environment's packages."""
    path_entries = [str(bin_dir), str(pathlib.Path(sys.executable).parent)]
    if _CURL is not None:
        curl_dir = str(pathlib.Path(_CURL).parent)
        if curl_dir not in path_entries:
            path_entries.append(curl_dir)
    for sys_dir in ("/usr/bin", "/bin"):
        if sys_dir not in path_entries:
            path_entries.append(sys_dir)
    return ":".join(path_entries)


def _cmd_args(calls: list[dict[str, object]], cmd: str) -> list[list[str]]:
    return [c["args"] for c in calls if c["cmd"] == cmd and isinstance(c["args"], list)]


def _run_pod(
    tmp_path: pathlib.Path,
    router: str,
    vllm: str = _WRITE_RESULT,
    *,
    engine_port: int | None = None,
    fail_first_health: bool = False,
    stub_curl: bool = False,
    workload_name: str | None = None,
    flow_rc: int | None = 0,
    artifacts_dir: str = "artifacts",
    bq_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, int | None, list[dict[str, object]]]:
    """Runs the script as the manifest's pod does, from tmp_path/pod, against
    local command stubs. flow_rc=None runs the real run_eval_flow.sh; an int
    runs a stub that exits with it. bq_env is the BigQuery gate's environment,
    BQ_UPLOAD=1 outside Buildkite by default."""
    if not stub_curl and _CURL is None:
        pytest.skip("curl not found on PATH")

    repo = tmp_path / "repo"
    scripts_dir = repo / ".buildkite" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    write_stub(scripts_dir, "parse_gke_results.py", "")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if flow_rc is None:
        (repo / "scripts").symlink_to(_REPO / "scripts")
    else:
        flow_dir = repo / "scripts" / "vllm" / "benchmarking"
        flow_dir.mkdir(parents=True)
        (flow_dir / "run_eval_flow.sh").write_text(_FLOW.format(rc=flow_rc))
        write_stub(bin_dir, "run_eval_flow", "")
    # run_benchmarks.sh, which run_eval_flow.sh calls, wants vllm importable.
    fake_vllm = tmp_path / "site" / "vllm"
    fake_vllm.mkdir(parents=True)
    (fake_vllm / "__init__.py").write_text("")

    write_stub(bin_dir, "vllm-router", router)
    write_stub(bin_dir, "vllm", vllm)
    write_stub(bin_dir, "lm_eval", _LM_EVAL)
    write_stub(bin_dir, "buildkite-agent", _RECORD_CWD)
    for noop in ("pip", "sleep"):
        write_stub(bin_dir, noop, "")
    if stub_curl:
        write_stub(bin_dir, "curl", "")
    elif fail_first_health:
        # Logged, so its calls are ordered against the router's start. The
        # first probe fails once, so the engine wait loop runs its retry body.
        assert _CURL is not None
        write_stub(
            bin_dir,
            "curl",
            f"""\
marker = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("health.failed_once")
if not marker.exists():
    marker.touch()
    sys.exit(7)
os.execv({_CURL!r}, [{_CURL!r}, *args])
""",
        )

    call_log = tmp_path / "calls.jsonl"
    cmd = [
        _BASH,
        str(_SCRIPT),
        "--prefill-chips=4",
        "--decode-chips=4",
        f"--repo-dir={repo}",
        f"--benchmark-results-dir={tmp_path / 'results'}",
    ]
    proxy_port: int | None = None
    if engine_port is not None:
        proxy_port = _free_port()
        cmd.extend(
            [
                "--prefill-host=127.0.0.1",
                "--decode-host=localhost",
                f"--engine-port={engine_port}",
                f"--proxy-port={proxy_port}",
            ]
        )

    env = {
        "PATH": _stub_path(bin_dir),
        "TEST_CALL_LOG": str(call_log),
        **({"BQ_UPLOAD": "1"} if bq_env is None else bq_env),
        "PYTHONPATH": str(tmp_path / "site"),
        "ARTIFACTS_DIR": artifacts_dir,
        "LM_EVAL_REQUEST_CACHE_ROOT": str(tmp_path / "lm_eval_cache"),
    }
    if workload_name is not None:
        env["WORKLOAD_NAME"] = workload_name

    pod_dir = tmp_path / "pod"
    pod_dir.mkdir()
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=pod_dir,
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    return proc, proxy_port, read_calls(call_log)


def test_every_cell_runs_through_vllm_router_and_is_published(tmp_path, make_gateway):
    engine = make_gateway()
    proc, proxy_port, calls = _run_pod(
        tmp_path,
        _ROUTER_UP,
        engine_port=engine.port,
        fail_first_health=True,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Waiting for prefill and decode health checks..." in proc.stdout
    assert _cmd_args(calls, "vllm-router") == [
        [
            "--host",
            "0.0.0.0",
            "--port",
            str(proxy_port),
            "--vllm-pd-disaggregation",
            "--prefill",
            f"http://127.0.0.1:{engine.port}",
            "--decode",
            f"http://localhost:{engine.port}",
            "--policy",
            "consistent_hash",
            "--request-timeout-secs",
            "5000",
            "--worker-startup-timeout-secs",
            "300",
            "--health-check-interval-secs",
            "30",
            "--disable-retries",
            "--listen-backlog",
            "1024",
            "--prometheus-host",
            "0.0.0.0",
            "--prometheus-port",
            str(proxy_port + 1),
        ]
    ]
    # The two engine checks that reached it, then the router's /health, which
    # the stub router forwards to the decode engine.
    assert engine.requests == [("GET", "/health")] * 3
    # vllm-router gives up on engines that are not healthy within
    # --worker-startup-timeout-secs, so it starts once both answer.
    engine_checks = [
        i
        for i, c in enumerate(calls)
        if c["cmd"] == "curl" and c["args"][-1].endswith(f":{engine.port}/health")
    ]
    assert len(engine_checks) == 3, calls
    assert max(engine_checks) < [c["cmd"] for c in calls].index("vllm-router"), calls

    results = tmp_path / "results"
    cells = _cmd_args(calls, "vllm")
    assert [argv[:2] for argv in cells] == [["bench", "serve"]] * len(_CELLS)
    for argv, (label, c, ilen, olen, prompts) in zip(cells, _CELLS, strict=True):
        for flag in (
            "--host=localhost",
            f"--port={proxy_port}",
            f"--label={label}",
            f"--max-concurrency={c}",
            f"--random-input-len={ilen}",
            f"--random-output-len={olen}",
            f"--num-prompts={prompts}",
            f"--result-file={results / label}.json",
        ):
            assert flag in argv, (label, flag, argv)

    published = _cmd_args(calls, "parse_gke_results.py")
    assert [argv[0] for argv in published] == [
        f"{results / label}.json" for label, *_ in _CELLS
    ]
    for argv, (label, *_) in zip(published, _CELLS, strict=True):
        assert argv[1].endswith(f"-{label}"), argv
        assert argv[2:] == [
            "--prefill-chips=4",
            "--decode-chips=4",
            "--proxy-kind=router",
        ]
    assert [argv[-1] for argv in _cmd_args(calls, "buildkite-agent")] == [
        *(f"{label}.json" for label, *_ in _CELLS),
        "artifacts/**/*",
    ]

    # Verify per-cell cross-command order: benchmark -> artifact upload -> BQ insert.
    cell_events = [
        c["cmd"]
        for c in calls
        if c["cmd"] in ("vllm", "buildkite-agent", "parse_gke_results.py")
    ]
    assert cell_events == [
        "vllm",
        "buildkite-agent",
        "parse_gke_results.py",
    ] * len(_CELLS) + ["buildkite-agent"]


def test_defaults_derive_engine_hosts_from_workload_name_and_use_default_ports(
    tmp_path,
):
    proc, _, calls = _run_pod(
        tmp_path,
        _ROUTER_IDLE,
        stub_curl=True,
        workload_name="qwen35-1p1d",
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _cmd_args(calls, "vllm-router") == [
        [
            "--host",
            "0.0.0.0",
            "--port",
            "10000",
            "--vllm-pd-disaggregation",
            "--prefill",
            "http://qwen35-1p1d-prefill-0-0.qwen35-1p1d:8000",
            "--decode",
            "http://qwen35-1p1d-decode-0-0.qwen35-1p1d:8000",
            "--policy",
            "consistent_hash",
            "--request-timeout-secs",
            "5000",
            "--worker-startup-timeout-secs",
            "300",
            "--health-check-interval-secs",
            "30",
            "--disable-retries",
            "--listen-backlog",
            "1024",
            "--prometheus-host",
            "0.0.0.0",
            "--prometheus-port",
            "10001",
        ]
    ]
    assert _cmd_args(calls, "curl") == [
        [
            "-fsS",
            "-m",
            "10",
            "http://qwen35-1p1d-prefill-0-0.qwen35-1p1d:8000/health",
        ],
        [
            "-fsS",
            "-m",
            "10",
            "http://qwen35-1p1d-decode-0-0.qwen35-1p1d:8000/health",
        ],
        ["-fsS", "-m", "5", "http://127.0.0.1:10000/health"],
    ]
    cells = _cmd_args(calls, "vllm")
    assert len(cells) == len(_CELLS)
    assert all("--port=10000" in argv for argv in cells)


def test_a_router_that_exits_at_startup_fails_the_run_before_any_cell(
    tmp_path, make_gateway
):
    proc, _, calls = _run_pod(tmp_path, _ROUTER_DIES, engine_port=make_gateway().port)

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert re.search(
        r"ERROR: vllm-router \(pid [1-9][0-9]*\) exited before answering /health\.",
        proc.stdout,
    ), proc.stdout
    assert len(_cmd_args(calls, "vllm-router")) == 1
    assert _cmd_args(calls, "vllm") == []


def test_a_router_that_exits_mid_sweep_stops_it_at_the_next_cell(
    tmp_path, make_gateway
):
    proc, _, calls = _run_pod(
        tmp_path,
        _ROUTER_UP,
        _WRITE_RESULT + _KILL_ROUTER,
        engine_port=make_gateway().port,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert re.search(
        r"ERROR: the proxy \(pid [1-9][0-9]*\) exited; nothing can reach the engines\.",
        proc.stdout,
    ), proc.stdout
    assert len(_cmd_args(calls, "vllm")) == 1


def test_a_router_that_never_answers_health_times_out(tmp_path):
    # Without curl every probe fails, and the timeout passes without one.
    if _CURL is None:
        pytest.skip("curl not found on PATH")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Up, but never listening. It outlives the run's timeout, so if
    # start_disagg_proxy left it running it would hold the pipes open and time
    # the run out.
    write_stub(bin_dir, "vllm-router", "import time\ntime.sleep(60)\n")
    # A no-op sleep, so the wait ends on its SECONDS deadline.
    write_stub(bin_dir, "sleep", "")
    proxy_port = _free_port()
    proc = subprocess.run(
        [
            _BASH,
            "-c",
            f'source "{_SCRIPT.parent / "disagg_proxy_lib.sh"}" && '
            f"start_disagg_proxy 127.0.0.1 127.0.0.1 8000 {proxy_port} 1",
        ],
        env={
            "PATH": _stub_path(bin_dir),
            "TEST_CALL_LOG": str(tmp_path / "calls.jsonl"),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert (
        f"ERROR: vllm-router did not answer /health on port {proxy_port} within 1s."
        in proc.stdout
    )


@pytest.mark.parametrize("flow_rc", [0, 7])
def test_the_accuracy_suites_run_after_the_cells_and_decide_the_exit_code(
    tmp_path, make_gateway, flow_rc
):
    proc, proxy_port, calls = _run_pod(
        tmp_path, _ROUTER_UP, engine_port=make_gateway().port, flow_rc=flow_rc
    )

    assert proc.returncode == flow_rc, proc.stdout + proc.stderr
    assert len(_cmd_args(calls, "parse_gke_results.py")) == len(_CELLS)
    cmds = [c["cmd"] for c in calls]
    last_parse = max(i for i, cmd in enumerate(cmds) if cmd == "parse_gke_results.py")
    assert cmds.index("run_eval_flow") > last_parse, cmds
    assert _cmd_args(calls, "run_eval_flow") == [
        [
            "--config",
            "qwen3.5-397b-fp8-1p1d",
            "--baseline-config",
            "qwen3.5-397b-fp8-tp1-dp8-ep",
            "--base-url",
            f"http://127.0.0.1:{proxy_port}",
        ]
    ]
    assert _cmd_args(calls, "buildkite-agent")[-1] == [
        "artifact",
        "upload",
        "artifacts/**/*",
    ]
    assert (tmp_path / "buildkite.cwd").read_text().splitlines()[-1] == str(
        tmp_path / "pod"
    )


def _manifest_benchmark_env() -> dict[str, str]:
    manifest = yaml.safe_load(_MANIFEST.read_text())
    jobs = {j["name"]: j for j in manifest["spec"]["replicatedJobs"]}
    container = jobs["benchmark"]["template"]["spec"]["template"]["spec"]["containers"][
        0
    ]
    return {
        item["name"]: str(item["value"])
        for item in container["env"]
        if "value" in item and not str(item["value"]).startswith("${")
    }


def test_the_accuracy_suites_pass_through_the_router(tmp_path, make_gateway):
    benchmark_env = _manifest_benchmark_env()
    assert benchmark_env["RUN_TYPE"] == "KUBE_DISAGG"
    assert benchmark_env["TPU_ACCELERATOR_TYPE"] == "tpu7x"
    assert benchmark_env["TPU_TOPOLOGY"] == "2x2x1"

    engine = make_gateway(model_ids=["Qwen/Qwen3.5-397B-A17B-FP8"])
    proc, _, calls = _run_pod(
        tmp_path,
        _ROUTER_UP,
        engine_port=engine.port,
        flow_rc=None,
        artifacts_dir="perf_eval_results",
        # BQ_UPLOAD=0 from the manifest keeps the real flow in dry-run SQL mode.
        bq_env={
            **benchmark_env,
            "CI_RUNNER": "kube",
            "BUILDKITE_COMMIT": "0123abcd",
        },
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    # ARTIFACTS_DIR is relative, as the pipeline sets it, and lands under the
    # directory the pod started in although run_eval_flow.sh runs from the repo.
    results = tmp_path / "pod" / "perf_eval_results" / "qwen3.5-397b-fp8-1p1d"
    assert (results / "eval_check_mmlu_pro.md").exists()
    assert (results / "eval_check_json_schema.md").exists()
    assert not (results / "results_gsm8k.json").exists()
    schema = json.loads((results / "results_json_schema.json").read_text())
    assert schema["meta"]["total_trials"] == 24
    # json_schema's requests reached the engine through the router.
    assert ("POST", "/v1/chat/completions") in engine.requests
    # Dry-run upload_results.py SQL reflects the chipless pod's manifest metadata.
    assert "'KUBE_DISAGG'" in proc.stdout, proc.stdout
    assert '"device_type": "tpu7x-2x2x1"' in proc.stdout, proc.stdout
    assert "unknown-device" not in proc.stdout, proc.stdout
    # The manifest's BQ_UPLOAD=0 holds back both the cells and the accuracy rows.
    assert not _cmd_args(calls, "parse_gke_results.py")
    assert "=== Skipping BigQuery upload ===" in proc.stdout, proc.stdout
    assert _cmd_args(calls, "buildkite-agent")[-1] == [
        "artifact",
        "upload",
        "perf_eval_results/**/*",
    ]


# A main build outside a PR, and the one case that uploads. Each other case
# changes one thing about it.
_MAIN = {"BUILDKITE_BRANCH": "main", "BUILDKITE_PULL_REQUEST": "false"}
_UPLOADS = {**_MAIN, "BQ_UPLOAD": "1"}
_BQ_GATE = [
    pytest.param(_UPLOADS, True, id="main"),
    pytest.param({**_UPLOADS, "BUILDKITE_PULL_REQUEST": "123"}, False, id="pr"),
    pytest.param({**_UPLOADS, "BUILDKITE_BRANCH": "dev"}, False, id="non-main-branch"),
    pytest.param(_MAIN, False, id="bq-upload-unset"),
    # The manifest's default.
    pytest.param({**_UPLOADS, "BQ_UPLOAD": "0"}, False, id="bq-upload-0"),
]


@pytest.mark.parametrize("env,uploads", _BQ_GATE)
def test_bigquery_upload_is_on_only_with_bq_upload_on_main(env, uploads):
    proc = subprocess.run(
        [
            _BASH,
            "-c",
            f'source "{_SCRIPT.parent / "disagg_proxy_lib.sh"}" && should_upload_bq',
        ],
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode == (0 if uploads else 1), proc.stdout + proc.stderr


@pytest.mark.parametrize("env,uploads", _BQ_GATE)
def test_the_cells_and_the_accuracy_rows_share_the_bigquery_gate(
    tmp_path, make_gateway, env, uploads
):
    proc, _, calls = _run_pod(
        tmp_path, _ROUTER_UP, engine_port=make_gateway().port, bq_env=env
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_cmd_args(calls, "parse_gke_results.py")) == (
        len(_CELLS) if uploads else 0
    )
    [flow_args] = _cmd_args(calls, "run_eval_flow")
    assert ("--skip-db-upload" not in flow_args) == uploads, flow_args


def test_python3_on_the_run_path_keeps_the_test_interpreters_environment(tmp_path):
    # The real flow's eval_json_schema.py imports yaml, so its python3 has to
    # see the packages of the environment the tests run in, venv included.
    proc, _, calls = _run_pod(tmp_path, _ROUTER_IDLE, _RECORD_PYTHON3, stub_curl=True)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _cmd_args(calls, "vllm")
    prefixes = (tmp_path / "python3.prefix").read_text().splitlines()
    assert set(prefixes) == {sys.prefix}


def test_the_1p1d_config_matches_the_engines_it_evaluates(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_stub(bin_dir, "vllm", 'print("\\n".join(args))')

    def argv(role: str) -> list[str]:
        proc = subprocess.run(
            [_BASH, str(_SCRIPT.parent / "disagg_engine.sh"), role],
            env={
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "POD_IP": "127.0.0.1",
                "TEST_CALL_LOG": str(tmp_path / "calls.jsonl"),
            },
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return proc.stdout.splitlines()

    def flags(role: str) -> dict[str, str]:
        return dict(
            line.split("=", 1)
            for line in argv(role)
            if line.startswith("--") and "=" in line
        )

    def flag_value(role: str, flag: str) -> str:
        args = argv(role)
        idx = args.index(flag)
        return args[idx + 1]

    config = subprocess.run(
        [_BASH, "-c", f'source "{_CONFIG}" && echo "$MAX_MODEL_LEN $MAX_NUM_SEQS"'],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.split()

    assert config[0] == flags("prefill")["--max-model-len"]
    assert config == [flags("decode")[f] for f in ("--max-model-len", "--max-num-seqs")]
    for role in ("prefill", "decode"):
        assert (
            flag_value(role, "--default-chat-template-kwargs")
            == '{"enable_thinking":false}'
        )

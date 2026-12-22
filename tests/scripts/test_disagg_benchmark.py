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
default pod host/port wiring, vllm-router startup and health monitoring, and
cell publishing order.
"""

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
# Records its pid, answers /health on --port, and stays up as _ROUTER_IDLE does.
_ROUTER_UP = (
    """\
import http.server, threading
pid_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("vllm-router.pid")
pid_file.write_text(str(os.getpid()))
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *_):
        pass
port = int(args[args.index("--port") + 1])
server = http.server.HTTPServer(("127.0.0.1", port), Health)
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
# Kills the router during the first cell.
_KILL_ROUTER = """\
import signal
pid_file = pathlib.Path(os.environ["TEST_CALL_LOG"]).with_name("vllm-router.pid")
os.kill(int(pid_file.read_text()), signal.SIGKILL)
pid_file.unlink()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _stub_path(bin_dir: pathlib.Path) -> str:
    """PATH for a run: the stubs first, then the real curl's directory."""
    path_entries = [str(bin_dir)]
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
) -> tuple[subprocess.CompletedProcess, int | None, list[dict[str, object]]]:
    """Runs the script as the manifest's pod does against local command stubs."""
    if not stub_curl and _CURL is None:
        pytest.skip("curl not found on PATH")

    repo = tmp_path / "repo"
    scripts_dir = repo / ".buildkite" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    write_stub(scripts_dir, "parse_gke_results.py", "")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "python3").symlink_to(sys.executable)
    write_stub(bin_dir, "vllm-router", router)
    write_stub(bin_dir, "vllm", vllm)
    write_stub(bin_dir, "buildkite-agent", "")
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
        "BQ_UPLOAD": "1",
    }
    if workload_name is not None:
        env["WORKLOAD_NAME"] = workload_name

    proc = subprocess.run(
        cmd,
        env=env,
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
    assert engine.requests == [("GET", "/health"), ("GET", "/health")]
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
        f"{label}.json" for label, *_ in _CELLS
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
    ] * len(_CELLS)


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

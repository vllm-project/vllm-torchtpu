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
"""Tests of .buildkite/kubernetes/disagg_benchmark.sh.

The argument checks pass --check-args, which makes the script exit once its
arguments are checked, or an argument the script rejects before that point.
PATH is an empty directory, so the script can start nothing but shell builtins.

--check-args prints the parse_gke_results.py command from the same helper
publish_result runs, so the chip flags asserted here are the ones each
published row gets.

The end-to-end runs point the script at a stub engine (make_gateway), and put
stubs of vllm-router, vllm, lm_eval, parse_gke_results.py and buildkite-agent
in its way that record how they were called. run_eval_flow.sh is the real one
or a stub that records its arguments.
"""

import json
import pathlib
import re
import shutil
import socket
import stat
import subprocess

import pytest
import yaml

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

# Records its arguments and pid, forwards every request on --port to the decode
# engine, and stays up until the script that started it exits.
_ROUTER_UP = """\
import http.server, os, pathlib, sys, threading, time, urllib.request
log = pathlib.Path(os.environ["STUB_LOG_DIR"])
(log / "vllm-router.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
(log / "vllm-router.pid").write_text(str(os.getpid()))
with (log / "events.log").open("a") as f:
    f.write("vllm-router\\n")
upstream = sys.argv[sys.argv.index("--decode") + 1]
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
    def log_message(self, *args):
        pass
class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32
port = int(sys.argv[sys.argv.index("--port") + 1])
server = Server(("127.0.0.1", port), Router)
threading.Thread(target=server.serve_forever, daemon=True).start()
parent = os.getppid()
while os.getppid() == parent:
    time.sleep(0.1)
"""
_ROUTER_DIES = """\
import os, pathlib, sys
log = pathlib.Path(os.environ["STUB_LOG_DIR"])
(log / "vllm-router.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
sys.exit(1)
"""
# Appends its arguments to $STUB_LOG_DIR/<name>.jsonl, one call per line.
_RECORD = """\
import json, os, pathlib, sys
with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / "{name}.jsonl").open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / "events.log").open("a") as f:
    f.write("{name}\\n")
"""
# Writes a cell whose requests all completed.
_WRITE_RESULT = """\
out = next(a for a in sys.argv if a.startswith("--result-file="))
pathlib.Path(out.split("=", 1)[1]).write_text('{"completed": 8, "failed": 0}\\n')
"""
# Kills the router during the first cell.
_KILL_ROUTER = """\
import signal
pid_file = pathlib.Path(os.environ["STUB_LOG_DIR"]) / "vllm-router.pid"
os.kill(int(pid_file.read_text()), signal.SIGKILL)
pid_file.unlink()
"""
# Records where it ran, for the relative upload of $ARTIFACTS_DIR.
_RECORD_CWD = """\
with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / "buildkite.cwd").open("a") as f:
    f.write(os.getcwd() + "\\n")
"""
# Writes a passing mmlu_pro result where run_eval_flow.sh asks for it.
_LM_EVAL = """\
import json, pathlib, sys
task = sys.argv[sys.argv.index("--tasks") + 1]
out = pathlib.Path(sys.argv[sys.argv.index("--output_path") + 1])
metrics = {
    "exact_match,custom-extract": 0.84,
    "exact_match_stderr,custom-extract": 0.01,
}
(out / f"results_{task}.json").write_text(json.dumps({"results": {task: metrics}}))
"""
# Stands in for run_eval_flow.sh: records its arguments and exits {rc}.
_FLOW = (
    "#!/bin/sh\n"
    'echo "run_eval_flow" >> "$STUB_LOG_DIR/events.log"\n'
    'printf "%s\\n" "$@" > "$STUB_LOG_DIR/run_eval_flow.args"\n'
    "exit {rc}\n"
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _write_exe(path: pathlib.Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _calls(tmp_path: pathlib.Path, name: str) -> list[list[str]]:
    log = tmp_path / f"{name}.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def _run_pod(
    tmp_path: pathlib.Path,
    engine_port: int,
    router: str,
    vllm: str = _WRITE_RESULT,
    flow_rc: int | None = 0,
    artifacts_dir: str = "artifacts",
    bq_env: dict[str, str] | None = None,
    *,
    fail_first_health: bool = False,
) -> tuple[subprocess.CompletedProcess, int]:
    """Runs the script as the manifest's pod does, from tmp_path/pod, with its
    paths, hosts and ports pointed at the stubs. flow_rc=None runs the real
    run_eval_flow.sh; an int runs a stub that exits with it. bq_env is the
    BigQuery gate's environment, BQ_UPLOAD=1 outside Buildkite by default.
    Returns the run and the proxy port."""
    repo = tmp_path / "repo"
    _write_exe(
        repo / ".buildkite" / "scripts" / "parse_gke_results.py",
        _RECORD.format(name="parse_gke"),
    )
    if flow_rc is None:
        (repo / "scripts").symlink_to(_REPO / "scripts")
    else:
        _write_exe(
            repo / "scripts" / "vllm" / "benchmarking" / "run_eval_flow.sh",
            _FLOW.format(rc=flow_rc),
        )
    # run_benchmarks.sh, which run_eval_flow.sh calls, wants vllm importable.
    fake_vllm = tmp_path / "site" / "vllm"
    fake_vllm.mkdir(parents=True)
    (fake_vllm / "__init__.py").write_text("")
    bin_dir = tmp_path / "bin"
    python = "#!/usr/bin/env python3\n"
    _write_exe(bin_dir / "vllm-router", python + router)
    _write_exe(bin_dir / "vllm", python + _RECORD.format(name="vllm") + vllm)
    _write_exe(bin_dir / "lm_eval", python + _LM_EVAL)
    _write_exe(
        bin_dir / "buildkite-agent",
        python + _RECORD.format(name="buildkite") + _RECORD_CWD,
    )
    for noop in ("pip", "sleep"):
        _write_exe(bin_dir / noop, "#!/bin/sh\n")
    # Real curl, with each call logged in order with the router's start.
    # When fail_first_health is True, fail the first probe once so the engine
    # wait loop executes its retry body before succeeding.
    curl_body = '#!/bin/sh\necho "curl $*" >> "$STUB_LOG_DIR/events.log"\n'
    if fail_first_health:
        curl_body += (
            'marker="$STUB_LOG_DIR/health.failed_once"\n'
            'if [ ! -e "$marker" ]; then\n'
            '  : > "$marker"\n'
            "  exit 7\n"
            "fi\n"
        )
    curl_body += 'exec /usr/bin/curl "$@"\n'
    _write_exe(bin_dir / "curl", curl_body)
    proxy_port = _free_port()
    pod_dir = tmp_path / "pod"
    pod_dir.mkdir()
    proc = subprocess.run(
        [
            _BASH,
            str(_SCRIPT),
            "--prefill-chips=4",
            "--decode-chips=4",
            f"--repo-dir={repo}",
            "--prefill-host=127.0.0.1",
            "--decode-host=localhost",
            f"--engine-port={engine_port}",
            f"--proxy-port={proxy_port}",
            f"--benchmark-results-dir={tmp_path / 'results'}",
        ],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "STUB_LOG_DIR": str(tmp_path),
            **({"BQ_UPLOAD": "1"} if bq_env is None else bq_env),
            "PYTHONPATH": str(tmp_path / "site"),
            "ARTIFACTS_DIR": artifacts_dir,
            "LM_EVAL_REQUEST_CACHE_ROOT": str(tmp_path / "lm_eval_cache"),
        },
        cwd=pod_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc, proxy_port


def test_every_cell_runs_through_vllm_router_and_is_published(tmp_path, make_gateway):
    engine = make_gateway()
    proc, proxy_port = _run_pod(
        tmp_path, engine.port, _ROUTER_UP, fail_first_health=True
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Waiting for prefill and decode health checks..." in proc.stdout
    assert (tmp_path / "vllm-router.args").read_text().splitlines() == [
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
        "--prometheus-host",
        "0.0.0.0",
        "--prometheus-port",
        str(proxy_port + 1),
    ]
    # vllm-router gives up on engines that are not healthy within
    # --worker-startup-timeout-secs, so it starts once both answer.
    events = (tmp_path / "events.log").read_text().splitlines()
    engine_checks = [i for i, e in enumerate(events) if f":{engine.port}/health" in e]
    assert len(engine_checks) == 3, events
    assert max(engine_checks) < events.index("vllm-router"), events

    results = tmp_path / "results"
    cells = _calls(tmp_path, "vllm")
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

    published = _calls(tmp_path, "parse_gke")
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
    assert [argv[-1] for argv in _calls(tmp_path, "buildkite")] == [
        *(f"{label}.json" for label, *_ in _CELLS),
        "artifacts/**/*",
    ]


def test_a_router_that_exits_at_startup_fails_the_run_before_any_cell(
    tmp_path, make_gateway
):
    proc, _ = _run_pod(tmp_path, make_gateway().port, _ROUTER_DIES)

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert re.search(
        r"ERROR: vllm-router \(pid [1-9][0-9]*\) exited before answering /health\.",
        proc.stdout,
    ), proc.stdout
    assert (tmp_path / "vllm-router.args").exists()
    assert _calls(tmp_path, "vllm") == []


def test_a_router_that_exits_mid_sweep_stops_it_at_the_next_cell(
    tmp_path, make_gateway
):
    proc, _ = _run_pod(
        tmp_path, make_gateway().port, _ROUTER_UP, vllm=_WRITE_RESULT + _KILL_ROUTER
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert re.search(
        r"ERROR: the proxy \(pid [1-9][0-9]*\) exited; nothing can reach the engines\.",
        proc.stdout,
    ), proc.stdout
    assert len(_calls(tmp_path, "vllm")) == 1


def test_a_router_that_never_answers_health_times_out(tmp_path):
    bin_dir = tmp_path / "bin"
    # Up, but never listening.
    _write_exe(bin_dir / "vllm-router", "#!/bin/sh\nexec /bin/sleep 30\n")
    # A no-op sleep, so the wait ends on its SECONDS deadline.
    _write_exe(bin_dir / "sleep", "#!/bin/sh\n")
    proxy_port = _free_port()
    proc = subprocess.run(
        [
            _BASH,
            "-c",
            f'source "{_SCRIPT.parent / "disagg_proxy_lib.sh"}" && '
            f"start_disagg_proxy 127.0.0.1 127.0.0.1 8000 {proxy_port} 1",
        ],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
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
    proc, proxy_port = _run_pod(
        tmp_path, make_gateway().port, _ROUTER_UP, flow_rc=flow_rc
    )

    assert proc.returncode == flow_rc, proc.stdout + proc.stderr
    assert len(_calls(tmp_path, "parse_gke")) == len(_CELLS)
    events = (tmp_path / "events.log").read_text().splitlines()
    last_parse = max(i for i, e in enumerate(events) if e == "parse_gke")
    assert events.index("run_eval_flow") > last_parse, events
    assert (tmp_path / "run_eval_flow.args").read_text().splitlines() == [
        "--config",
        "qwen3.5-397b-fp8-1p1d",
        "--baseline-config",
        "qwen3.5-397b-fp8-tp1-dp8-ep",
        "--base-url",
        f"http://127.0.0.1:{proxy_port}",
    ]
    assert _calls(tmp_path, "buildkite")[-1] == ["artifact", "upload", "artifacts/**/*"]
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
    proc, _ = _run_pod(
        tmp_path,
        engine.port,
        _ROUTER_UP,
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
    assert _calls(tmp_path, "buildkite")[-1] == [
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
    proc, _ = _run_pod(tmp_path, make_gateway().port, _ROUTER_UP, bq_env=env)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_calls(tmp_path, "parse_gke")) == (len(_CELLS) if uploads else 0)
    flow_args = (tmp_path / "run_eval_flow.args").read_text().splitlines()
    assert ("--skip-db-upload" not in flow_args) == uploads, flow_args


def test_the_1p1d_config_matches_the_engines_it_evaluates(tmp_path):
    bin_dir = tmp_path / "bin"
    _write_exe(bin_dir / "vllm", '#!/bin/sh\nprintf "%s\\n" "$@"\n')

    def argv(role: str) -> list[str]:
        proc = subprocess.run(
            [_BASH, str(_SCRIPT.parent / "disagg_engine.sh"), role],
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "POD_IP": "127.0.0.1"},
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

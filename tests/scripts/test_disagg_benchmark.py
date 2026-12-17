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
stubs of the proxy, vllm, parse_gke_results.py and buildkite-agent in its way
that record how they were called.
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

# Records its arguments and stays up until the script that started it exits.
_TOY_PROXY_UP = """\
import os, pathlib, sys, time
log = pathlib.Path(os.environ["STUB_LOG_DIR"])
(log / "toy_proxy.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
parent = os.getppid()
while os.getppid() == parent:
    time.sleep(0.1)
"""
_TOY_PROXY_DIES = """\
import os, pathlib, sys
log = pathlib.Path(os.environ["STUB_LOG_DIR"])
(log / "toy_proxy.args").write_text("\\n".join(sys.argv[1:]) + "\\n")
sys.exit(1)
"""
# Appends its arguments to $STUB_LOG_DIR/<name>.jsonl, one call per line.
_RECORD = """\
import json, os, pathlib, sys
with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / "{name}.jsonl").open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
"""
# Writes a cell whose requests all completed.
_WRITE_RESULT = """\
out = next(a for a in sys.argv if a.startswith("--result-file="))
pathlib.Path(out.split("=", 1)[1]).write_text('{"completed": 8, "failed": 0}\\n')
"""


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
    toy_proxy: str,
    *,
    fail_first_health: bool = False,
) -> tuple[subprocess.CompletedProcess, int]:
    """Runs the script as the manifest's pod does, with its paths, hosts and
    ports pointed at the stubs. Returns the run and the proxy port."""
    repo = tmp_path / "repo"
    _write_exe(repo / "examples" / "disagg" / "toy_proxy_server.py", toy_proxy)
    _write_exe(
        repo / ".buildkite" / "scripts" / "parse_gke_results.py",
        _RECORD.format(name="parse_gke"),
    )
    bin_dir = tmp_path / "bin"
    python = "#!/usr/bin/env python3\n"
    _write_exe(bin_dir / "vllm", python + _RECORD.format(name="vllm") + _WRITE_RESULT)
    _write_exe(bin_dir / "buildkite-agent", python + _RECORD.format(name="buildkite"))
    for noop in ("pip", "sleep"):
        _write_exe(bin_dir / noop, "#!/bin/sh\n")
    if fail_first_health:
        _write_exe(
            bin_dir / "curl",
            "#!/bin/sh\n"
            'marker="$STUB_LOG_DIR/health.failed_once"\n'
            'if [ ! -e "$marker" ]; then\n'
            '  : > "$marker"\n'
            "  exit 7\n"
            "fi\n"
            'exec /usr/bin/curl "$@"\n',
        )
    proxy_port = _free_port()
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
            "BQ_UPLOAD": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc, proxy_port


def test_every_cell_runs_through_the_toy_proxy_and_is_published(tmp_path, make_gateway):
    engine = make_gateway()
    proc, proxy_port = _run_pod(
        tmp_path, engine.port, _TOY_PROXY_UP, fail_first_health=True
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Waiting for prefill and decode health checks..." in proc.stdout
    assert (tmp_path / "toy_proxy.args").read_text().splitlines() == [
        "--host",
        "0.0.0.0",
        "--port",
        str(proxy_port),
        "--prefiller-host",
        "127.0.0.1",
        "--prefiller-port",
        str(engine.port),
        "--decoder-host",
        "localhost",
        "--decoder-port",
        str(engine.port),
    ]
    assert ("GET", "/health") in engine.requests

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
        assert argv[2:] == ["--prefill-chips=4", "--decode-chips=4"]
    assert [argv[-1] for argv in _calls(tmp_path, "buildkite")] == [
        f"{label}.json" for label, *_ in _CELLS
    ]


def test_a_proxy_that_exits_fails_the_run_before_any_cell(tmp_path):
    # Nothing listens on the engine port, so the script waits on the engines
    # and finds the proxy gone.
    proc, _ = _run_pod(tmp_path, _free_port(), _TOY_PROXY_DIES)

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert re.search(
        r"ERROR: the proxy \(pid [1-9][0-9]*\) exited; nothing can reach the engines\.",
        proc.stdout,
    ), proc.stdout
    assert (tmp_path / "toy_proxy.args").exists()
    assert _calls(tmp_path, "vllm") == []

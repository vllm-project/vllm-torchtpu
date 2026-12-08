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
"""Argument checks of .buildkite/kubernetes/disagg_benchmark.sh.

Every run passes --check-args, which makes the script exit once its arguments
are checked, or an argument the script rejects before that point. PATH is an
empty directory, so the script can start nothing but shell builtins.

--check-args prints the parse_gke_results.py command from the same helper
publish_result runs, so the chip flags asserted here are the ones each
published row gets.
"""

import pathlib
import shutil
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


def _check_args(tmp_path, *args, env_extra: dict | None = None) -> tuple[int, str]:
    env = {"PATH": str(tmp_path)}
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [_BASH, str(_SCRIPT), *args, "--check-args"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _publish_output(*chip_args, proxy_kind: str = "router") -> str:
    """What --check-args prints: the command publish_result runs for a cell,
    one argument per line, with placeholders for the file and record id."""
    argv = [
        "python3",
        "/workspace/vllm-torchtpu/.buildkite/scripts/parse_gke_results.py",
        "RESULT_FILE",
        "RECORD_ID",
        *chip_args,
        f"--proxy-kind={proxy_kind}",
    ]
    return "Arguments are valid; each cell is published with:\n" + "".join(
        f"{arg}\n" for arg in argv
    )


@pytest.mark.parametrize("proxy_kind", ["router", "toy"])
def test_check_args_includes_proxy_kind_flag(tmp_path, proxy_kind):
    assert _check_args(tmp_path, env_extra={"DISAGG_PROXY": proxy_kind}) == (
        0,
        _publish_output(proxy_kind=proxy_kind),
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

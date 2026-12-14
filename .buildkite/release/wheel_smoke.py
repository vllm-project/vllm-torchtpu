#!/usr/bin/env python3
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
"""The checks of the wheel smoke test (smoke_test_wheels.sh).

    wheel_smoke.py check_venv <venv> <version>
    wheel_smoke.py check_results <results-dir>

Standard library only: check_venv runs under the new venv's Python, which has
the wheels' packages and nothing else.
"""

import importlib.metadata
import importlib.util
import inspect
import json
import os
import pathlib
import sys

_MODULES = ("vllm", "vllm_torchtpu")
_DISTRIBUTIONS = ("vllm-torchtpu", "vllm-torchtpu-core")


def check_venv(venv: str, version: str) -> None:
    """Exit unless this Python loads the wheels' packages from `venv`.

    That is, unless vllm and vllm_torchtpu are found inside `venv` and both
    distributions have `version`. Run it with the venv's Python.
    """
    root = os.path.realpath(venv)
    for module in _MODULES:
        # find_spec locates the package without importing it.
        spec = importlib.util.find_spec(module)
        origin = os.path.realpath(spec.origin) if spec and spec.origin else None
        print(f"{module}: {origin}")
        if origin is None or not origin.startswith(root + os.sep):
            sys.exit(f"ERROR: {module} is not installed in the venv ({origin}).")
    for dist in _DISTRIBUTIONS:
        found = importlib.metadata.version(dist)
        print(f"{dist}=={found}")
        if found != version:
            sys.exit(f"ERROR: {dist} is {found}, not {version}.")


def check_results(results_dir: str) -> None:
    """Exit unless every measured run_benchmarks.sh run completed every request.

    <cell>.json in `results_dir` is a measured run; <cell>.warmupN.json and
    <cell>.profile.json are not.
    """
    results = sorted(
        path
        for path in pathlib.Path(results_dir).glob("isl*_osl*_c*.json")
        if path.name.count(".") == 1
    )
    if not results:
        sys.exit(f"ERROR: no result file in {results_dir}.")
    for path in results:
        result = json.loads(path.read_text(encoding="utf-8"))
        completed, prompts = result.get("completed"), result.get("num_prompts")
        print(f"{path.name}: {completed} of {prompts} requests completed")
        if not prompts or completed != prompts:
            sys.exit(f"ERROR: {path.name}: not every request completed.")


def main() -> None:
    commands = {"check_venv": check_venv, "check_results": check_results}
    command = commands.get(sys.argv[1]) if len(sys.argv) > 1 else None
    args = sys.argv[2:]
    if command is None or len(args) != len(inspect.signature(command).parameters):
        sys.exit(
            "Usage: wheel_smoke.py check_venv <venv> <version>\n"
            "       wheel_smoke.py check_results <results-dir>"
        )
    command(*args)


if __name__ == "__main__":
    main()

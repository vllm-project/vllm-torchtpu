#!/bin/bash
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

# Smoke test the two wheels this build made, as a user of
# `pip install vllm-torchtpu==<version>` runs them: install them into a new
# venv (docs/getting_started/installation.md), then serve Qwen3-0.6B from that
# venv and send it requests (run_benchmarks.sh --config qwen3-0.6b-tp1, the
# server and load of the perf lane's step of that name). Run in a TPU pod by
# the wheel lane, after check_wheels (.buildkite/pipeline_build_wheels.yml).
#
# The CI image has vllm and vllm_torchtpu installed from source and names the
# checkout in PYTHONPATH. So the script clears PYTHONPATH, works outside the
# checkout, and stops unless both packages are the venv's.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/lib.sh"

CONFIG="qwen3-0.6b-tp1"
VERSION="$(release_version)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# The pod uploads what is under ARTIFACTS_DIR (kubernetes/run.sh), which is
# relative to the directory the step starts in.
RESULTS="${WORK}/results"
if [[ -n "${ARTIFACTS_DIR:-}" ]]; then
    RESULTS="${ARTIFACTS_DIR}/wheel_smoke"
    [[ "${RESULTS}" == /* ]] || RESULTS="${PWD}/${RESULTS}"
fi
# Only this run's result files are read below.
rm -rf "${RESULTS}"

unset PYTHONPATH
cd "${WORK}"

echo "--- :inbox_tray: Wheels built in this build"
buildkite-agent artifact download "dist/*" .
ls -l dist

echo "--- :package: Installing vllm-torchtpu==${VERSION} into a new venv"
UV="$(command -v uv || install_uv "${WORK}/uv")"
VENV="${WORK}/venv"
"${UV}" venv --python 3.12 "${VENV}"
# torch and torchvision from the PyTorch CPU index, as the install guide says.
UV_TORCH_BACKEND=cpu "${UV}" pip install --no-config \
    --python "${VENV}/bin/python" --find-links "${WORK}/dist" \
    "vllm-torchtpu==${VERSION}"
export PATH="${VENV}/bin:${PATH}"

echo "--- :mag: The packages that run are the venv's"
# The `vllm` that run_benchmarks.sh starts (`which vllm`).
VLLM_BIN="$(command -v vllm || true)"
echo "vllm command: ${VLLM_BIN}"
[[ "${VLLM_BIN}" == "${VENV}/bin/vllm" ]] \
    || die "vllm on PATH is '${VLLM_BIN}', not the venv's."
python3 - "${VENV}" "${VERSION}" <<'EOF'
import importlib.metadata
import importlib.util
import os
import sys

venv, version = os.path.realpath(sys.argv[1]), sys.argv[2]
for module in ("vllm", "vllm_torchtpu"):
    # find_spec locates the package without importing it.
    spec = importlib.util.find_spec(module)
    origin = os.path.realpath(spec.origin) if spec and spec.origin else None
    print(f"{module}: {origin}")
    if origin is None or not origin.startswith(venv + os.sep):
        sys.exit(f"ERROR: {module} is not installed in the venv ({origin}).")
for dist in ("vllm-torchtpu", "vllm-torchtpu-core"):
    found = importlib.metadata.version(dist)
    print(f"{dist}=={found}")
    if found != version:
        sys.exit(f"ERROR: {dist} is {found}, not {version}.")
EOF

echo "+++ :rocket: Serving from the venv (run_benchmarks.sh --config ${CONFIG})"
bash "${REPO_ROOT}/scripts/vllm/benchmarking/run_benchmarks.sh" \
    --config "${CONFIG}" --results-dir "${RESULTS}"

# run_benchmarks.sh fails when the server dies, not when requests fail
# (`vllm bench serve` exits 0 either way), so read the result files.
echo "--- :white_check_mark: Requests completed"
python3 - "${RESULTS}" <<'EOF'
import json
import pathlib
import sys

# <cell>.json is a measured run; <cell>.warmupN.json and <cell>.profile.json
# are not.
results = sorted(
    path
    for path in pathlib.Path(sys.argv[1]).glob("isl*_osl*_c*.json")
    if path.name.count(".") == 1
)
if not results:
    sys.exit(f"ERROR: no result file in {sys.argv[1]}.")
for path in results:
    result = json.loads(path.read_text(encoding="utf-8"))
    completed, prompts = result.get("completed"), result.get("num_prompts")
    print(f"{path.name}: {completed} of {prompts} requests completed")
    if not prompts or completed != prompts:
        sys.exit(f"ERROR: {path.name}: not every request completed.")
EOF

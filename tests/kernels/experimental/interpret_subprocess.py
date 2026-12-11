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
"""Run a kernel test file as a script on several host CPU devices, for the
checks that run kernels in TPU interpret mode: the host device count
(XLA_FLAGS) must be set before JAX starts, so the file runs in a child
process and prints its results as one ``RESULT <json>`` line."""

import json
import os
import subprocess
import sys

# Below the CPU lane's 600 s pytest timeout, which the module-scoped fixture
# that calls this counts against, so this one fires first and shows the
# child's output.
TIMEOUT_S = 540


def run_on_cpu_devices(script: str, devices: int, **env: str) -> dict:
    """``python script`` on ``devices`` CPU devices, with ``env`` added to
    the environment; the JSON of its last ``RESULT`` line."""
    flags = os.environ.get("XLA_FLAGS", "")
    child_env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        # bf16 rounded after every op in the interpreted kernel, as on the TPU.
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={devices}"
        " --xla_allow_excess_precision=false",
        **env,
    )
    proc = subprocess.run(
        [sys.executable, script],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])

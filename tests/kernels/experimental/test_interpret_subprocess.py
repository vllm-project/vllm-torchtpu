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
"""The interpret-mode tests' subprocess harness: the child's environment and
the result it returns."""

import pytest

from tests.kernels.experimental.interpret_subprocess import run_on_cpu_devices

pytestmark = pytest.mark.cpu_test

CHILD = """
import json, os
print("noise")
print("RESULT " + json.dumps({
    "flags": os.environ["XLA_FLAGS"].split(),
    "platforms": os.environ["JAX_PLATFORMS"],
    "extra": os.environ.get("HARNESS_EXTRA"),
}))
"""


def test_the_child_runs_on_cpu_devices_with_bf16_rounded_after_every_op(
    tmp_path, monkeypatch
):
    """The child gets the device count and excess precision off, as on the
    TPU, on top of the shell's own XLA flags, plus the environment the test
    adds; the harness returns its RESULT line."""
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/dev/null")
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    result = run_on_cpu_devices(str(script), 8, HARNESS_EXTRA="on")
    assert result["platforms"] == "cpu"
    assert result["extra"] == "on"
    assert result["flags"] == [
        "--xla_dump_to=/dev/null",
        "--xla_force_host_platform_device_count=8",
        "--xla_allow_excess_precision=false",
    ]

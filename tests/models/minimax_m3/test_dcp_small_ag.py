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
"""TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES: the MSA DCP attention's small
all-gathers (query heads, candidates, LSEs) as one-round Pallas remote DMAs
(`axis_all_gather`), in Pallas interpret mode on the (lane, dcp) mesh of 8
CPU devices (a subprocess: the device count is fixed at JAX start-up):
`msa_dcp_heads._dcp_attend` bit for bit flag on vs off at the served decode
row counts (96 / 128 / 192), the head-parallel decode rows' all-to-all merge,
a cap that takes only the candidates and LSEs, the gathered query heads, and
a negative control (blocks one slot off change the output)."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dcp_small_ag_spmd.py"
)


def _run(*argv, timeout=3000):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
    )
    res = subprocess.run(
        [sys.executable, _WORKER, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize(
    "reqs,pad,modes",
    [
        (12, 0, "control"),  # T 96
        (15, 8, "partial"),  # T 128 (a padding tile)
        (24, 0, ""),  # T 192
    ],
)
def test_dcp_attend_flag_on_matches_off(reqs, pad, modes):
    _run(str(reqs), str(pad), modes)


def test_dcp_attend_a2a_merge_and_gathered():
    _run("4", "0", "a2a")
    _run("4", "0", "gathered")

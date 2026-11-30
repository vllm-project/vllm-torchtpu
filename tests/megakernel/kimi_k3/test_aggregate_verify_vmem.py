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
"""Compile-only guard: the aggregate engine's DCP32 B2x8 verify stack fits TPU7x
VMEM with the device margin of ``tools/megakernel/aot_stack.py --aot``, under the
kernel config the aggregate engine installs (``runner.py``: EP8 prefill experts,
row-sparse MLA prefill, ``AGGREGATE_PREFILL``). Compiled for tpu7x:2x2x4 from
abstract operands (no device, no weights) in a subprocess."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm_torchtpu.megakernel.kimi_k3.config import AGGREGATE_PREFILL

pytestmark = pytest.mark.tpu_test

AGGREGATE = {
    "prefill_expert_parallel": 8,
    "mla_sparse_prefill": "rows",
    **AGGREGATE_PREFILL,
}


def test_aggregate_b2x8_verify_stack_compiles_with_the_device_margin():
    root = Path(__file__).resolve().parents[3]
    path = [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.pathsep.join(path)}
    sets = []
    for key, value in AGGREGATE.items():
        sets += ["--set", f"{key}={value}"]
    # B2x8: 16 rows of 8-row sequences, 64 pages a request (1M context at DCP32).
    stack = ["tools/megakernel/aot_stack.py", "16", "8", "64", "--aot"]
    done = subprocess.run(
        [sys.executable, *stack, *sets],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    assert "AOT compiled for TPU7x" in done.stdout

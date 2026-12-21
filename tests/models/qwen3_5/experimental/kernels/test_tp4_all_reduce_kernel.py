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
"""Hierarchical TP4 all-reduce kernel against its fixed summation order.

The kernel cases need 8 devices. Off TPU they run on 8 CPU devices in a child
process (the host device count is fixed when JAX starts), with the kernel in
the Pallas TPU interpreter; the TPU test runs the real kernel.
"""

import json
import os
import subprocess
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.qwen3_5.experimental.kernels import tp4_all_reduce as kernel
from vllm_torchtpu.models.qwen3_5.experimental.kernels.tp4_all_reduce import (
    supports,
    supports_hidden,
    tp4_all_reduce,
    vmem_scratch_bytes,
)

NUM_DEVICES = 8
# (rows, hidden, column blocks per quarter)
KERNEL_CASES = ((16, 2048, 1), (23, 2048, 2), (92, 2048, 4))
# The interpreter's VMEM limit: above every case's scratch.
INTERPRET_VMEM_LIMIT_BYTES = 64 << 20
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
CHILD_TIMEOUT_S = 540


def _bf16(a):
    return np.asarray(
        jnp.asarray(a, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    )


def _reference(x):
    """x [dp, 4, R, H] (bf16 values) -> bf16(bf16(P0+P1) + bf16(P2+P3)) per dp."""
    return _bf16(_bf16(x[:, 0] + x[:, 1]) + _bf16(x[:, 2] + x[:, 3]))


def _vmem_limit_bytes(interpret):
    if interpret:
        return INTERPRET_VMEM_LIMIT_BYTES
    from jax.experimental.pallas import tpu as pltpu

    # The serving op's limit (ops/tp4_all_reduce.VMEM_LIMIT_FRACTION).
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)


def _run(x, num_blocks, max_rows, interpret, vmem_limit_bytes=None):
    """The all-reduce of ``x``, and how many kernel calls its trace made."""
    if vmem_limit_bytes is None:
        vmem_limit_bytes = _vmem_limit_bytes(interpret)
    devices = sorted(jax.devices(), key=lambda d: d.id)[:NUM_DEVICES]
    mesh = Mesh(np.array(devices).reshape(2, 4), ("dp", "tp"))
    xs = jax.device_put(
        jnp.asarray(x, jnp.bfloat16), NamedSharding(mesh, P("dp", "tp"))
    )
    # Counts the kernel calls in the trace: the fallback cases' value checks
    # pass on the kernel's sums too.
    with mock.patch.object(
        kernel, "tp4_all_reduce_local", wraps=kernel.tp4_all_reduce_local
    ) as kernel_spy:
        out = jax.jit(
            lambda a: tp4_all_reduce(
                a,
                mesh=mesh,
                dp_axis="dp",
                tp_axis="tp",
                num_blocks=num_blocks,
                max_rows=max_rows,
                collective_id=0,
                vmem_limit_bytes=vmem_limit_bytes,
                interpret=interpret,
            )
        )(xs)
    return np.asarray(jax.device_get(out)).astype(np.float32), kernel_spy.call_count


def _results() -> dict:
    """Every case on this process's first 8 devices."""
    interpret = jax.devices()[0].platform == "cpu"
    results = {}
    for rows, hidden, num_blocks in KERNEL_CASES:
        rng = np.random.default_rng(rows + num_blocks)
        x = _bf16(rng.standard_normal((2, 4, rows, hidden)).astype(np.float32))
        out, calls = _run(x, num_blocks, 256, interpret)
        want = np.broadcast_to(_reference(x)[:, None], out.shape)
        results[f"{rows}:{hidden}:{num_blocks}"] = bool(np.array_equal(out, want))
        results[f"{rows}:{hidden}:{num_blocks}_kernel_calls"] = calls
    # Above max_rows, or scratch above half the VMEM limit: XLA's all-reduce.
    rng = np.random.default_rng(3)
    x = _bf16(rng.standard_normal((2, 4, 32, 2048)).astype(np.float32))
    for name, max_rows, vmem_limit_bytes in (
        ("rows", 16, None),
        ("vmem", 256, 2 * vmem_scratch_bytes(32, 2048) - 1),
    ):
        out, calls = _run(x, 4, max_rows, interpret, vmem_limit_bytes)
        results[f"fallback_{name}_kernel_calls"] = calls
        results[f"fallback_{name}_ranks_equal"] = bool(
            np.array_equal(out, np.broadcast_to(out[:, :1], out.shape))
        )
        results[f"fallback_{name}_max_abs_err"] = float(
            np.abs(out[:, 0] - x.sum(axis=1)).max()
        )
    return results


@pytest.fixture(scope="module")
def interpreted():
    """`_results()` on 8 interpreted CPU devices, in a child process."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        # bf16 rounded after every add, as on the TPU and in _reference.
        XLA_FLAGS=" ".join(
            [
                *flags,
                f"{_DEVICE_COUNT_FLAG}={NUM_DEVICES}",
                "--xla_allow_excess_precision=false",
            ]
        ),
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


def _check(results):
    for rows, hidden, num_blocks in KERNEL_CASES:
        case = f"{rows}:{hidden}:{num_blocks}"
        assert results[case], case
        assert results[f"{case}_kernel_calls"] == 1, case
    # XLA's all-reduce: every TP rank holds the same sum, within bf16 rounding
    # of the exact one.
    for name in ("rows", "vmem"):
        assert results[f"fallback_{name}_kernel_calls"] == 0, name
        assert results[f"fallback_{name}_ranks_equal"], name
        assert results[f"fallback_{name}_max_abs_err"] <= 0.1, name


def test_supports():
    vmem = 48 << 20
    assert supports_hidden(8192, 4) and not supports_hidden(8192 + 128, 4)
    assert supports(92, 8192, 4, 256, vmem)
    assert supports(1, 8192, 4, 256, vmem) and supports(256, 8192, 4, 256, vmem)
    assert not supports(0, 8192, 4, 256, vmem)
    assert not supports(257, 8192, 4, 256, vmem)
    assert not supports(92, 8192 + 128, 4, 256, vmem)
    assert supports(23, 2048, 4, 256, vmem) and not supports(23, 2048, 8, 256, vmem)
    # 1.75 x rows x hidden bf16, rows padded to 16.
    assert vmem_scratch_bytes(256, 32768) == 28 << 20
    assert vmem_scratch_bytes(23, 2048) == vmem_scratch_bytes(32, 2048)
    # 256 rows of hidden 32768 stage 28 MiB, more than half of 48 MiB: XLA.
    assert not supports(256, 32768, 4, 256, vmem)
    assert supports(128, 32768, 4, 256, vmem)
    assert supports(256, 32768, 4, 256, 56 << 20)


def test_interpreted_kernel_matches_fixed_order(interpreted):
    _check(interpreted)


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_kernel_matches_fixed_order_on_tpu():
    if jax.devices()[0].platform != "tpu" or len(jax.devices()) < NUM_DEVICES:
        pytest.skip(f"needs {NUM_DEVICES} TPU devices")
    _check(_results())


if __name__ == "__main__":
    print("RESULT " + json.dumps(_results()))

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
"""The small all-gather on 2, 4 and 8 devices.

On CPU, this file runs as a script in a subprocess, because the host device
count (XLA_FLAGS) must be set before JAX starts; it uses TPU interpret mode
with the race detector, so it checks the DMA protocol and the result, not
Mosaic lowering or the barrier (as test_butterfly_all_reduce.py). On TPU the
compiled kernel is checked against `lax.all_gather`. Every case chains two
calls.
"""

import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import small_all_gather as sag

MAX_DEVICES = 8
# (ranks, rows, width, dtype): the GLM-5.3 indexer's decode buckets (4 and 2
# rows of 512 pool ids over 8 ranks), other rank counts, and bf16.
CASES = [
    (8, 4, 512, "int32"),
    (8, 2, 512, "int32"),
    (8, 1, 128, "int32"),
    (4, 4, 512, "int32"),
    (2, 8, 256, "int32"),
    (8, 16, 512, "bfloat16"),
]


def _chain(n, m, w, dtype):
    """shard_map'd fn: x [n * m, w] -> two chained gathers -> [n, n * m, w]."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices(), key=lambda d: d.id)[:n]
    mesh = Mesh(np.asarray(devices), ("x",))
    call = sag.all_gather_call("x", n, m, w, jnp.dtype(dtype))

    def chain(x):
        first = call(x).reshape(n * m, w)
        # The second call gathers a slice that depends on every rank's block.
        me = jax.lax.axis_index("x")
        return call(jax.lax.dynamic_slice_in_dim(first, ((me + 1) % n) * m, m, 0))

    return jax.jit(
        jax.shard_map(
            chain, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
    )


def _inputs(n, m, w, dtype, seed):
    rng = np.random.default_rng(seed)
    if dtype == "int32":
        return rng.integers(-1, 32768, (n * m, w)).astype(np.int32)
    return rng.integers(-256, 256, (n * m, w)).astype(np.float32)


def _want(x, n, m, w):
    """Every rank's result of the chain: rank r gathers block (i + 1) % n of
    the first gather from every rank i, i.e. block (i + 1) % n of x."""
    blocks = x.reshape(n, m, w)
    second = blocks[(np.arange(n) + 1) % n]
    return np.broadcast_to(second, (n, n, m, w))


def _run(cases):
    import jax.numpy as jnp

    result = {}
    for i, (n, m, w, dtype) in enumerate(cases):
        x = _inputs(n, m, w, dtype, i)
        out = np.asarray(_chain(n, m, w, dtype)(jnp.asarray(x, jnp.dtype(dtype))))
        got = out.astype(x.dtype).reshape(n, n, m, w)
        result[f"{n}:{m}:{w}:{dtype}"] = bool(np.array_equal(got, _want(x, n, m, w)))
    return result


def _worker():
    import jax

    # The race detector's verdict has no public accessor (as in
    # test_butterfly_all_reduce.py).
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu

    assert len(jax.devices("cpu")) == MAX_DEVICES
    pltpu.reset_tpu_interpret_mode_state()
    with contextlib.redirect_stdout(io.StringIO()):
        result = _run(CASES)
    races = bool(interpret_pallas_call.races.races_found)
    print("RESULT " + json.dumps({"cases": result, "races_found": races}))


@pytest.fixture(scope="module")
def on_cpu_devices():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={MAX_DEVICES}",
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=540,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("n, m, w, dtype", CASES)
def test_all_gather_on_cpu_devices(on_cpu_devices, n, m, w, dtype):
    assert on_cpu_devices["cases"][f"{n}:{m}:{w}:{dtype}"]
    assert not on_cpu_devices["races_found"]


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_all_gather_on_tpu():
    import jax

    if jax.default_backend() != "tpu" or len(jax.devices()) < MAX_DEVICES:
        pytest.skip("needs 8 TPU devices")
    assert all(_run(CASES).values())


def test_supported_bounds_the_block():
    assert sag.supported(8, 4, 512, np.int32)
    assert sag.supported(8, 16, 512, np.int32)
    assert not sag.supported(8, 17, 512, np.int32)  # past MAX_BLOCK_BYTES
    assert not sag.supported(8, 4, 500, np.int32)  # not lane-aligned
    assert not sag.supported(1, 4, 512, np.int32)


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        _worker()

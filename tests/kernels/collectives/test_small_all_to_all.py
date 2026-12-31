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
"""The small all-to-all on 2, 4 and 8 devices, against `lax.all_to_all`.

On CPU this file runs as a script in a subprocess (the host device count must
be set before JAX starts), in TPU interpret mode with the race detector, as
test_small_all_gather.py. Every case chains two calls.
"""

import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import small_all_to_all as sa2a

MAX_DEVICES = 8
# (ranks, rows per block, width, dtype): GLM-5.3 sparse MLA row split blocks at
# the 32- and 256-token decode buckets (4 / 32 rows x 8 heads of 512).
CASES = [
    (8, 32, 512, "bfloat16"),
    (8, 256, 512, "bfloat16"),
    (4, 16, 256, "bfloat16"),
    (2, 8, 128, "int32"),
]


def _chain(n, m, w, dtype, kernel: bool):
    """x [n * n * m, w] per rank... -> two chained all-to-alls -> [n, m, w]."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices(), key=lambda d: d.id)[:n]
    mesh = Mesh(np.asarray(devices), ("x",))
    if kernel:
        call = sa2a.all_to_all_call("x", n, m, w, jnp.dtype(dtype))
    else:

        def call(x):
            y = jax.lax.all_to_all(x.reshape(n * m, w), "x", 0, 0, tiled=True)
            return y.reshape(n, m, w)

    def chain(x):
        first = call(x.reshape(n, m, w))
        return call(jnp.roll(first, 1, axis=0) + 1)

    return jax.jit(
        jax.shard_map(
            chain, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
    )


def _run(cases):
    import jax.numpy as jnp

    result = {}
    for i, (n, m, w, dtype) in enumerate(cases):
        rng = np.random.default_rng(i)
        x = jnp.asarray(rng.integers(-256, 256, (n * n * m, w)), jnp.dtype(dtype))
        got = np.asarray(_chain(n, m, w, dtype, True)(x))
        want = np.asarray(_chain(n, m, w, dtype, False)(x))
        result[f"{n}:{m}:{w}:{dtype}"] = bool(np.array_equal(got, want))
    return result


def _worker():
    import jax

    # The race detector's verdict has no public accessor (as in
    # test_small_all_gather.py).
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
def test_all_to_all_on_cpu_devices(on_cpu_devices, n, m, w, dtype):
    assert on_cpu_devices["cases"][f"{n}:{m}:{w}:{dtype}"]
    assert not on_cpu_devices["races_found"]


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_all_to_all_on_tpu():
    import jax

    if jax.default_backend() != "tpu" or len(jax.devices()) < MAX_DEVICES:
        pytest.skip("needs 8 TPU devices")
    assert all(_run(CASES).values())


def test_supported_bounds_the_block():
    assert sa2a.supported(8, 32, 512, "bfloat16")
    assert sa2a.supported(8, 256, 512, "bfloat16")
    assert not sa2a.supported(8, 1024, 512, "bfloat16")  # past MAX_BLOCK_BYTES
    assert not sa2a.supported(8, 8, 512, "bfloat16")  # not a whole bf16 tile
    assert not sa2a.supported(8, 32, 500, "bfloat16")  # not lane-aligned
    assert not sa2a.supported(1, 32, 512, "bfloat16")


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        _worker()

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
"""The butterfly all-reduce on 2, 4 and 8 CPU devices.

The device checks run this file as a script in a subprocess, because the host
device count (XLA_FLAGS) must be set before JAX starts. They use TPU interpret
mode with the race detector, so they check the DMA protocol and the arithmetic
(bitwise, against the butterfly's roundings in plain NumPy), not Mosaic
lowering, TPU timing, or the barrier: the interpreter gives every call fresh
buffers, so a write into a partner that has not entered the call cannot land
in another kernel's memory here. Every case chains two calls.
"""

import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import butterfly_all_reduce as bf

LANES = 128
MAX_DEVICES = 8
# (ranks, rows, hidden, live rows): every live-row bucket and either side of
# it, the full path, the pair form (4 and 8 ranks, 256 KiB at 64 x 2048 and
# 32 x 4096, also on a folded slab) and the direct form (4 ranks, up to 16 KiB:
# 16 x 2048 with 4 live rows, 16 x 512).
CASES = [
    (4, 16, 512, 16),
    (4, 16, 512, 4),
    (4, 16, 2048, 16),
    (4, 16, 2048, 4),
    (4, 16, 2048, 5),
    (4, 16, 2048, 9),
    (4, 16, 2048, 1),
    (4, 64, 2048, 64),
    (4, 64, 2048, 33),
    (4, 64, 2048, 16),
    (2, 16, 512, 16),
    (2, 16, 512, 3),
    (8, 16, 512, 16),
    (8, 16, 512, 5),
    (8, 64, 2048, 64),
    (8, 64, 2048, 33),
    (8, 32, 4096, 32),
    # the pair form on the live-row slabs of a 16-row call: 32 and 64 KiB
    (8, 16, 4096, 4),
    (8, 16, 4096, 8),
    (8, 16, 4096, 1),
    # the pair scatter-gather form: every row at 512 KiB and 1 MiB, a 256 KiB slab
    (8, 64, 4096, 64),
    (8, 128, 4096, 128),
    (8, 64, 4096, 20),
    (8, 32, 4096, 16),
    (8, 32, 4096, 9),
    (8, 32, 4096, 5),
]


def _bf16(a: np.ndarray) -> np.ndarray:
    """Round f32 to bf16 (nearest even), kept as f32."""
    bits = a.astype(np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.view(np.float32)


def _reference(x: np.ndarray, rows: int) -> np.ndarray:
    """[n, m, h] bf16-valued partials -> every rank's result: step s adds the
    partner whose index differs in bit s, in f32, rounded to bf16."""
    n = x.shape[0]
    v = x.copy()
    s = 1
    while s < n:
        v = _bf16(v + v[np.arange(n) ^ s])
        s *= 2
    v[:, rows:] = 0
    return v


def _worker():
    import jax
    import jax.numpy as jnp

    # The race detector's verdict has no public accessor (as in
    # test_moe_tp_decode_kernel.py).
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == MAX_DEVICES, devices
    rng = np.random.default_rng(0)
    result = {}
    for n, m, h, live in CASES:
        mesh = Mesh(np.asarray(devices[:n]), ("x",))
        call = bf.all_reduce_call("x", n, m, h, LANES)

        def chain(x, lv, call=call):
            return call(lv, call(lv, x))

        fn = jax.jit(
            jax.shard_map(
                chain,
                mesh=mesh,
                in_specs=(P("x"), P()),
                out_specs=P("x"),
                check_vma=False,
            )
        )
        x = _bf16(rng.standard_normal((n, m, h)).astype(np.float32))
        pltpu.reset_tpu_interpret_mode_state()
        with contextlib.redirect_stdout(io.StringIO()):
            out = (
                np.asarray(
                    jax.block_until_ready(
                        fn(
                            jnp.asarray(x.reshape(n * m, h), jnp.bfloat16),
                            jnp.asarray([live], jnp.int32),
                        )
                    )
                )
                .astype(np.float32)
                .reshape(n, m, h)
            )
        rows = bf.bucket_rows(m, h, LANES, live)
        want = _reference(_reference(x, rows), rows)
        result[f"{n}:{m}:{h}:{live}"] = {
            "rows": rows,
            "bitexact": bool(np.array_equal(out, want)),
            "races_found": bool(interpret_pallas_call.races.races_found),
        }
    print("RESULT " + json.dumps(result))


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


@pytest.mark.parametrize("n, m, h, live", CASES)
def test_all_reduce_on_cpu_devices(on_cpu_devices, n, m, h, live):
    case = on_cpu_devices[f"{n}:{m}:{h}:{live}"]
    assert case["bitexact"], case
    assert not case["races_found"], case


@pytest.mark.parametrize(
    "m, h, live, rows",
    [
        (16, 2048, 4, 4),
        (16, 2048, 5, 8),
        (16, 2048, 9, 16),
        (64, 2048, 16, 16),
        (64, 2048, 64, 64),
        (32, 2048, 9, 16),
        # a 4-row bucket of [16, 256] refolds to 64 lanes; none of [16, 128] fits
        (16, 256, 4, 8),
        (16, 128, 4, 16),
        (16, 4096, 1, 4),
    ],
)
def test_live_row_buckets(m, h, live, rows):
    assert bf.bucket_rows(m, h, LANES, live) == rows


def test_barrier_weights_separate_the_rounds():
    # the pair forms at 8 ranks: self and the chip pair, then 3 other chips
    assert bf.barrier_weights([2, 3]) == [4, 1]
    for counts in ([2, 3], [2, 1], [2, 1, 1], [5]):
        weights = bf.barrier_weights(counts)
        for k, (count, weight) in enumerate(zip(counts, weights)):
            later = sum(c * w for c, w in zip(counts[k + 1 :], weights[k + 1 :]))
            # one signal short of the round is below its wait, whatever
            # later rounds have sent
            assert (count - 1) * weight + later < count * weight


def test_reference_rounds_each_step():
    # 1 + 2^-8 is not a bf16; the butterfly rounds the pair sum before the
    # cross-chip add, which a single f32 sum would not.
    x = np.zeros((4, 1, 1), np.float32)
    x[:, 0, 0] = [1.0, 2.0**-8, 0.0, 0.0]
    assert _reference(x, 1)[0, 0, 0] == 1.0


def test_selftest_ok_checks_the_reduced_rows_and_the_zero_tail():
    x = bf.selftest_inputs(4, 16, 256)
    want = x.sum(0)
    assert bf.selftest_ok(x, want, 16)
    tail = want.copy()
    tail[4:] = 0
    assert bf.selftest_ok(x, tail, 4)
    assert not bf.selftest_ok(x, want, 4)


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        _worker()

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
"""kernels/post_attention_tail.py against the ops it replaces.

The staged all-reduce with the tail as its epilogue runs in Pallas TPU
interpret mode on 32 CPU devices, in a child process (the device count is
fixed when JAX starts). The reference is the served path's math in numpy:
the summed partials plus the residual rounded to bf16, the f32 norm of the
rounded sum times (weight + 1), the router and shared-gate dots.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from vllm_torchtpu.kernels import post_attention_tail as pat

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def test_fits_the_decode_buckets():
    for rows in (16, 32, 64, 128):
        assert pat.fits(rows, 8192, 512), rows
    assert not pat.fits(8, 8192, 512)  # no whole row strip
    assert not pat.fits(2048, 8192, 512)  # the all-reduce's VMEM
    assert not pat.fits(64, 8192, 500)


def test_tail_interpret():
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=32"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__, "tail"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "TAIL_OK" in out.stdout, out.stdout[-2000:]


def _bf16(a):
    import jax.numpy as jnp

    return np.asarray(jnp.asarray(a, jnp.float32).astype(jnp.bfloat16), np.float32)


def _reference(parts, residual, norm_w, gate_w, sg_w, eps):
    """The served path's tail in numpy (f32 arithmetic, bf16 roundings)."""
    import jax.numpy as jnp

    def f32(a):
        return np.asarray(jnp.asarray(a).astype(jnp.float32))

    res = _bf16(parts.sum(0) + f32(residual))
    var = (res * res).mean(axis=1, keepdims=True)
    normed = _bf16(res / np.sqrt(var + eps) * (f32(norm_w)[None] + 1.0))
    logits = _bf16(normed @ f32(gate_w))
    gate = _bf16(1.0 / (1.0 + np.exp(-_bf16(normed @ f32(sg_w)))))
    return res, normed, logits, gate


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _check_tail_in_process() -> None:
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.collectives import staged_tp32

    # Two all-reduce lanes of 16 rows.
    rows, hidden, experts, eps = 32, 4096, 128, 1e-6
    rng = np.random.default_rng(11)
    # Integer partials: their sum is exact in bf16 in any order.
    parts = rng.integers(-3, 4, size=(32, rows, hidden)).astype(np.float32)
    residual = jnp.asarray(rng.standard_normal((rows, hidden)) * 2, jnp.bfloat16)
    norm_w = jnp.asarray(rng.standard_normal(hidden) * 0.1, jnp.bfloat16)
    gate_w = jnp.asarray(rng.standard_normal((hidden, experts)) * 0.02, jnp.bfloat16)
    sg_w = jnp.asarray(rng.standard_normal((hidden, 1)) * 0.02, jnp.bfloat16)
    want = _reference(parts, residual, norm_w, gate_w, sg_w, eps)

    order = [int(i) for i in np.random.default_rng(7).permutation(32)]
    devices = []
    for p in order:  # a scrambled 2x2x4 slice
        chip = p // 2
        coords = (chip % 2, (chip // 2) % 2, chip // 4)
        devices.append(SimpleNamespace(coords=coords, core_on_chip=p % 2))
    table, _ = staged_tp32.layout(staged_tp32.device_coords(devices))
    mesh = Mesh(np.array(jax.devices()), ("x",))

    def run(norm_weight, valid=None):
        def local(t, i, x, res, nw, gw, sw, n):
            return pat.all_reduce_tail(
                x,
                t[i[0]],
                res,
                nw,
                gw,
                sw.reshape(1, -1),
                eps=eps,
                valid_rows=None if valid is None else n,
            )

        f = jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P(), P("x"), P("x"), P("x")) + (P(),) * 3 + (P("x"),),
                out_specs=(P("x"),) * 4,
                check_vma=False,
            )
        )
        with pltpu.force_tpu_interpret_mode():
            outs = f(
                jnp.asarray(table),
                jnp.arange(32, dtype=jnp.int32),
                jnp.asarray(parts.reshape(32 * rows, hidden), jnp.bfloat16),
                jnp.tile(residual, (32, 1)),
                norm_weight,
                gate_w,
                sg_w,
                jnp.full((32,), valid or 0, jnp.int32),
            )
        return [np.asarray(o.astype(jnp.float32)).reshape(32, rows, -1) for o in outs]

    res, normed, logits, gate = run(norm_w)
    names = ("residual", "normed", "logits", "gate")
    # XLA:CPU keeps excess precision across bf16 roundings and sums in
    # another order: relative errors, a bf16 ulp's worth.
    tols = (0.0, 5e-3, 5e-3, 5e-3)
    for m in range(32):
        assert np.all(gate[m] == gate[m][:, :1]), m  # every lane holds the gate
        for name, got, ref, tol in zip(
            names, (res, normed, logits, gate[:, :, :1]), want, tols, strict=True
        ):
            err = _rel(got[m], ref)
            assert err <= tol, (name, m, err)
    # 9 valid rows: the first lane's rows come out bit for bit as above; the
    # second lane is not exchanged and adds a zero sum to the residual.
    part = run(norm_w, valid=9)
    for got, full in zip(part, (res, normed, logits, gate), strict=True):
        np.testing.assert_array_equal(got[:, :16], full[:, :16])
    res_f32 = np.asarray(residual.astype(jnp.float32))
    for m in range(32):
        np.testing.assert_array_equal(part[0][m, 16:], res_f32[16:])
    # The padding lane is not normalized: its normalized rows are zero.
    np.testing.assert_array_equal(part[1][:, 16:], 0)
    assert all(np.all(np.isfinite(got)) for got in part)
    # Fault: the norm weight without its +1 is caught downstream.
    bad = run(norm_w - jnp.asarray(1, jnp.bfloat16))
    assert _rel(bad[1][0], want[1]) > 5e-2 and _rel(bad[2][0], want[2]) > 5e-2
    print("TAIL_OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["tail"]:
        _check_tail_in_process()

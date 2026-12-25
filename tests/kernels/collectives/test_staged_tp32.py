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
"""Tests for kernels/collectives/staged_tp32.py.

The kernel runs in Pallas TPU interpret mode on 32 CPU devices, in a child
process (the device count is fixed when JAX starts).
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import staged_tp32

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 900
_STAGES = {
    "default": staged_tp32.DEFAULT_STAGES,
    "mesh_order": (("core",), ("x",), ("y",), ("z",)),
    "grouped": (("z",), ("x", "y"), ("core",)),
}


def _slice_devices(order: list[int]) -> list[SimpleNamespace]:
    """32 fake devices of a 2x2x4 slice; device i is physical core order[i]."""
    devices = []
    for p in order:
        chip = p // 2
        coords = (chip % 2, (chip // 2) % 2, chip // 4)
        devices.append(SimpleNamespace(coords=coords, core_on_chip=p % 2))
    return devices


def _orders() -> dict[str, list[int]]:
    return {
        "ascending": list(range(32)),
        "scrambled": [int(i) for i in np.random.default_rng(7).permutation(32)],
    }


def test_unsupported_reason():
    assert staged_tp32.unsupported_reason(_slice_devices(list(range(32)))) is None
    assert "16 devices" in staged_tp32.unsupported_reason(
        _slice_devices(list(range(16)))
    )
    flat = [
        SimpleNamespace(coords=(i // 2, 0, 0), core_on_chip=i % 2) for i in range(32)
    ]
    assert "2x2x4" in staged_tp32.unsupported_reason(flat)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chip_peer_and_core(seed):
    """chip_peer names the other TensorCore of the rank's chip and core_of the
    rank's own, on scrambled slices."""
    order = [int(i) for i in np.random.default_rng(seed).permutation(32)]
    devices = _slice_devices(order)
    table, _ = staged_tp32.layout(staged_tp32.device_coords(devices))
    for m, d in enumerate(devices):
        peer = devices[int(staged_tp32.chip_peer(table[m]))]
        assert peer.coords == d.coords and peer.core_on_chip != d.core_on_chip
        assert int(staged_tp32.core_of(table[m])) == d.core_on_chip


def test_all_gather_fits_the_decode_buckets_only():
    ascending = tuple(range(32))
    permuted = tuple(reversed(ascending))
    assert staged_tp32.all_gather_fits((2, 8192), np.dtype("bfloat16"), permuted)
    assert staged_tp32.all_gather_fits((8, 8192), np.dtype("bfloat16"), permuted)
    assert not staged_tp32.all_gather_fits((48, 8192), np.dtype("bfloat16"), permuted)
    assert staged_tp32.all_gather_fits((48, 8192), np.dtype("bfloat16"), ascending)


@pytest.mark.parametrize("stages", list(_STAGES))
@pytest.mark.parametrize("order", list(_orders()))
def test_layout_peers_and_q(stages, order):
    """Each stage's peers share every other axis, together they cover the
    group, and the q values are a permutation."""
    st = _STAGES[stages]
    coords = staged_tp32.device_coords(_slice_devices(_orders()[order]))
    table, qs = staged_tp32.layout(coords, st)
    assert sorted(qs) == list(range(32))
    npeer = sum(staged_tp32._size(s) - 1 for s in st)
    for m, c in enumerate(coords):
        assert table[m, 0] == qs[m]
        col = 1
        for stage in st:
            g = staged_tp32._size(stage)
            peers = [int(p) for p in table[m, col : col + g - 1]]
            assert len(set(peers + [m])) == g
            for p in peers:
                assert all(coords[p][a] == c[a] for a in c if a not in stage)
                assert table[m, npeer + col + peers.index(p)] == qs[p]
            col += g - 1


def _spawn(tag: str) -> None:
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
        [sys.executable or "python3", __file__, tag],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "STAGED_OK" in out.stdout, out.stdout[-2000:]


def test_all_gather_interpret():
    _spawn("all_gather")


def test_all_reduce_interpret():
    _spawn("all_reduce")


def test_produce_and_all_gather_interpret():
    _spawn("produce")


def test_produce_and_all_gather_side_interpret():
    _spawn("side")


def test_all_reduce_fits_bf16_decode_partials():
    bf16 = np.dtype("bfloat16")
    assert staged_tp32.all_reduce_fits((64, 8192), bf16)
    assert staged_tp32.all_reduce_fits((128, 8192), bf16)
    assert not staged_tp32.all_reduce_fits((64, 8192), np.dtype("float32"))
    assert not staged_tp32.all_reduce_fits((64, 7168), bf16)
    assert not staged_tp32.all_reduce_fits((2048, 8192), bf16)


def _gather(devices, stages, x, *, table=None, lanes=1):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()), ("x",))
    layout_table, qs = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    table = layout_table if table is None else table
    rows = x.shape[0] // 32

    def local(t, idx, v):
        out = staged_tp32.all_gather(v, t[idx[0]], qs, stages=stages, lanes=lanes)
        return out.reshape(32 * rows, -1)

    f = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode():
        out = f(jnp.asarray(table), jnp.arange(32, dtype=jnp.int32), x)
    return np.asarray(out).reshape(32, 32 * rows, -1)


def _check_all_gather_in_process() -> None:
    import jax.numpy as jnp
    import ml_dtypes

    rng = np.random.default_rng(3)
    for order in _orders().values():
        devices = _slice_devices(order)
        for stages in _STAGES.values():
            for rows, lanes in ((1, 1), (2, 1), (2, 2), (1, 2)):
                x = jnp.asarray(
                    rng.standard_normal((32 * rows, 256)), dtype=jnp.bfloat16
                )
                out = _gather(devices, stages, x, lanes=lanes)
                want = np.asarray(x)
                for m in range(32):
                    np.testing.assert_array_equal(
                        out[m].view(ml_dtypes.bfloat16), want, err_msg=f"{stages} {m}"
                    )
    # The shipped lane count, on columns that split into it.
    devices = _slice_devices(_orders()["scrambled"])
    x = jnp.asarray(rng.standard_normal((64, 1024)), dtype=jnp.bfloat16)
    out = _gather(
        devices, staged_tp32.DEFAULT_STAGES, x, lanes=staged_tp32.ALL_GATHER_LANES
    )
    for m in range(32):
        np.testing.assert_array_equal(
            out[m].view(ml_dtypes.bfloat16), np.asarray(x), err_msg=f"lanes {m}"
        )
    # Fault: a table that sends the z stage to the wrong ring peer must not
    # reproduce the gather.
    devices = _slice_devices(list(range(32)))
    stages = staged_tp32.DEFAULT_STAGES
    table, _ = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    bad = table.copy()
    bad[:, 0] = table[:, 0][np.roll(np.arange(32), 1)]
    x = jnp.asarray(rng.standard_normal((64, 256)), dtype=jnp.bfloat16)
    out = _gather(devices, stages, x, table=bad)
    assert not np.array_equal(out[0], np.asarray(x)), "the fault was not caught"
    print("STAGED_OK")


def _reduce(devices, stages, x, *, table=None, lane_rows=None, valid_rows=None):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()), ("x",))
    layout_table, _ = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    table = layout_table if table is None else table

    def local(t, idx, v, n):
        return staged_tp32.all_reduce(
            v,
            t[idx[0]],
            stages=stages,
            lane_rows=lane_rows or v.shape[0],
            valid_rows=None if valid_rows is None else n,
        )

    f = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(), P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    n = jnp.full((32,), valid_rows or 0, jnp.int32)
    with pltpu.force_tpu_interpret_mode():
        out = f(jnp.asarray(table), jnp.arange(32, dtype=jnp.int32), x, n)
    return np.asarray(out, np.float32).reshape(32, -1, x.shape[1])


def _check_all_reduce_in_process() -> None:
    import jax.numpy as jnp

    rng = np.random.default_rng(5)
    # Integer partials: every partial and full sum is exact in bf16, so any
    # summation order gives the same bits.
    parts = rng.integers(-4, 5, size=(32, 16, 4096)).astype(np.float32)
    x = jnp.asarray(parts.reshape(32 * 16, 4096), jnp.bfloat16)
    want = parts.sum(0)
    for order in _orders().values():
        devices = _slice_devices(order)
        for stages in _STAGES.values():
            out = _reduce(devices, stages, x)
            for m in range(32):
                np.testing.assert_array_equal(out[m], want, err_msg=f"{stages} {m}")
    # Lanes of 32 and 16 rows, and 48 (does not split: one lane).
    tall = rng.integers(-4, 5, size=(32, 64, 4096)).astype(np.float32)
    devices = _slice_devices(_orders()["scrambled"])
    for lane_rows in (32, 16, 48):
        out = _reduce(
            devices,
            staged_tp32.DEFAULT_STAGES,
            jnp.asarray(tall.reshape(32 * 64, 4096), jnp.bfloat16),
            lane_rows=lane_rows,
        )
        for m in range(32):
            np.testing.assert_array_equal(
                out[m], tall.sum(0), err_msg=f"{lane_rows} {m}"
            )
    # The shipped lanes (16 rows) at the 128-row bucket, and fewer rows than
    # one bf16 tile (a strip of 8).
    for rows in (128, 8):
        parts = rng.integers(-4, 5, size=(32, rows, 4096)).astype(np.float32)
        out = _reduce(
            devices,
            staged_tp32.DEFAULT_STAGES,
            jnp.asarray(parts.reshape(32 * rows, 4096), jnp.bfloat16),
            lane_rows=staged_tp32.ALL_REDUCE_LANE_ROWS,
        )
        for m in range(32):
            np.testing.assert_array_equal(out[m], parts.sum(0), err_msg=f"{rows} {m}")
    # Valid rows: the lanes (16 rows) holding rows [0, n) get their sums, the
    # others zero, at the 64-row bucket.
    for n in (1, 16, 23, 40, 64):
        out = _reduce(
            devices,
            staged_tp32.DEFAULT_STAGES,
            jnp.asarray(tall.reshape(32 * 64, 4096), jnp.bfloat16),
            lane_rows=staged_tp32.ALL_REDUCE_LANE_ROWS,
            valid_rows=n,
        )
        lanes_sum = tall.sum(0)
        lanes_sum[-(-n // 16) * 16 :] = 0
        for m in range(32):
            np.testing.assert_array_equal(out[m], lanes_sum, err_msg=f"valid {n} {m}")
    # Fault: peers' q swapped in the table sends each rank the wrong columns.
    devices = _slice_devices(list(range(32)))
    stages = staged_tp32.DEFAULT_STAGES
    table, _ = staged_tp32.layout(staged_tp32.device_coords(devices), stages)
    npeer = sum(staged_tp32._size(s) - 1 for s in stages)
    bad = table.copy()
    bad[:, 1 + npeer : 1 + 2 * npeer] = np.roll(
        table[:, 1 + npeer : 1 + 2 * npeer], 1, axis=1
    )
    out = _reduce(devices, stages, x, table=bad)
    assert not np.array_equal(out[0], want), "the fault was not caught"
    print("STAGED_OK")


def _check_produce_in_process() -> None:
    """A block the kernel produces from an HBM operand through VMEM scratch
    (as the routing MoE output reduction does) gathers like the block itself,
    in mesh order and through the staging copy of a scrambled slice."""
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    def double(x_hbm, buf, sem, block):
        copy = pltpu.make_async_copy(x_hbm, buf, sem.at[0])
        copy.start()
        copy.wait()
        block[...] = buf[...] * 2

    rng = np.random.default_rng(5)
    mesh = Mesh(np.array(jax.devices()), ("x",))
    for order in _orders().values():
        devices = _slice_devices(order)
        table, qs = staged_tp32.layout(staged_tp32.device_coords(devices))
        x = jnp.asarray(rng.standard_normal((64, 512)), dtype=jnp.bfloat16)

        def local(t, idx, v, qs=qs):
            out = staged_tp32.produce_and_all_gather(
                double,
                (v,),
                [pl.BlockSpec(memory_space=pl.ANY)],
                v.shape,
                v.dtype,
                t[idx[0]],
                qs,
                scratch_shapes=[
                    pltpu.VMEM(v.shape, v.dtype),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            )
            return out.reshape(-1, v.shape[1])

        f = jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P(), P("x"), P("x")),
                out_specs=P("x"),
                check_vma=False,
            )
        )
        with pltpu.force_tpu_interpret_mode():
            out = f(jnp.asarray(table), jnp.arange(32, dtype=jnp.int32), x)
        out = np.asarray(out).reshape(32, 64, -1)
        want = np.asarray(x * 2)
        for m in range(32):
            np.testing.assert_array_equal(
                out[m].view(ml_dtypes.bfloat16), want, err_msg=f"produce {m}"
            )
    print("STAGED_OK")


def _check_side_in_process() -> None:
    """A `Side` whose program DMAs its own operand, runs steps between the
    gather's lanes, then writes the output from the gathered blocks (mesh
    index m's block, here added to its own rows) gets every rank's block as
    `produce` made it, on every rank, for an ascending and a scrambled slice;
    a fault that skips a step is caught."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    rows = 2

    def double(x_ref, block):
        block[...] = x_ref[...] * 2

    def side(y, steps):
        def program(y_hbm, buf, sem, out):
            copy = pltpu.make_async_copy(y_hbm, buf, sem.at[0])
            copy.start()
            yield
            copy.wait()
            yield
            for k in range(steps):
                buf[...] = buf[...] * 3 + k
                yield []
            block = yield staged_tp32.GATHERED
            for m in range(32):
                r = slice(m * rows, (m + 1) * rows)
                out[r, :] = buf[r, :] + block(m)[...].astype(jnp.float32)

        return staged_tp32.Side(
            operands=(y,),
            in_specs=(pl.BlockSpec(memory_space=pl.ANY),),
            scratch_shapes=(
                pltpu.VMEM(y.shape, y.dtype),
                pltpu.SemaphoreType.DMA((1,)),
            ),
            out_shapes=(jax.ShapeDtypeStruct(y.shape, y.dtype),),
            program=program,
        )

    rng = np.random.default_rng(9)
    mesh = Mesh(np.array(jax.devices()), ("x",))
    x = jnp.asarray(rng.standard_normal((32 * rows, 512)), dtype=jnp.bfloat16)
    # Small integers: every step's arithmetic is exact.
    y = jnp.asarray(rng.integers(-100, 100, (32 * 32 * rows, 512)), jnp.float32)
    for order in _orders().values():
        devices = _slice_devices(order)
        table, qs = staged_tp32.layout(staged_tp32.device_coords(devices))
        for steps, caught in ((2, False), (1, True)):

            def local(t, idx, v, w, qs=qs, steps=steps):
                return staged_tp32.produce_and_all_gather(
                    double,
                    (v,),
                    [pl.BlockSpec(memory_space=pltpu.VMEM)],
                    v.shape,
                    v.dtype,
                    t[idx[0]],
                    qs,
                    side=side(w, steps),
                )

            f = jax.jit(
                jax.shard_map(
                    local,
                    mesh=mesh,
                    in_specs=(P(), P("x"), P("x"), P("x")),
                    out_specs=P("x"),
                    check_vma=False,
                )
            )
            with pltpu.force_tpu_interpret_mode():
                out = f(jnp.asarray(table), jnp.arange(32, dtype=jnp.int32), x, y)
            want = np.asarray(y).reshape(32, 32 * rows, -1) * 9 + 1
            want = want + np.asarray(x * 2, np.float32)[None]
            same = np.array_equal(np.asarray(out).reshape(want.shape), want)
            assert same != caught, (steps, order)
    print("STAGED_OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["side"]:
        _check_side_in_process()
    elif sys.argv[1:] == ["all_gather"]:
        _check_all_gather_in_process()
    elif sys.argv[1:] == ["produce"]:
        _check_produce_in_process()
    elif sys.argv[1:] == ["all_reduce"]:
        _check_all_reduce_in_process()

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
"""The Pallas collectives on 8 devices against a float32 sum.

`test_all_reduce.py` runs each check on 8 interpreted CPU devices, in a
subprocess (the CPU device count is fixed when JAX starts, and the rest of
the session expects one CPU device), and compiled on 8 TPU chips.

Run:  python collective_checks.py {two_shot,ring,rows} [--interpret]
"""

import argparse
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives import all_reduce

N = 8
# The ring in the link order of a 2 x 4 grid of devices (not mesh order).
RING = (0, 2, 4, 6, 7, 5, 3, 1)


# Each device's block of a stacked argument or result.
_ROWS = P("x")


def _mapped(mesh, fn, in_specs=_ROWS, out_specs=_ROWS):
    return jax.jit(
        jax.shard_map(
            fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )
    )


def _f32(x) -> np.ndarray:
    return np.asarray(x.astype(jnp.float32))


def _within_hop_rounding(got: np.ndarray, want: np.ndarray) -> None:
    """Rounded to bf16 at each of the 7 hops, as XLA's ring all-reduce is."""
    np.testing.assert_allclose(got, want, rtol=0, atol=0.02 * np.abs(want).max())


def check_two_shot(mesh: Mesh, interpret: bool) -> None:
    """The one- and two-shot all-reduce and the fused matmul: each device
    sums the 8 copies in float32 and rounds once, so the result is the
    float32 sum rounded to bf16, bit for bit."""
    n = N
    # Two-shot splits: 8 column slices, a 2 x 4 grid ([64, 1536] and
    # [128, 512]) and a 4 x 2 grid ([128, 256]).
    cases = (
        (True, 16, 2048),
        (False, 16, 2048),
        (False, 64, 1536),
        (False, 128, 512),
        (False, 128, 256),
    )
    assert [all_reduce.two_shot_split(r, c, n) for _, r, c in cases[1:]] == [
        (1, 8),
        (2, 4),
        (2, 4),
        (4, 2),
    ]
    for oneshot, rows, cols in cases:
        x = jax.random.normal(jax.random.key(cols), (n * rows, cols), jnp.float32)
        x = x.astype(jnp.bfloat16)
        total = x.astype(jnp.float32).reshape(n, rows, cols).sum(0)
        want = _f32(total.astype(jnp.bfloat16))
        kernel = functools.partial(
            all_reduce.all_reduce_shard,
            axis_name="x",
            num_devices=n,
            oneshot=oneshot,
            collective_id=0,
            interpret=interpret,
        )
        got = _f32(_mapped(mesh, kernel)(x)).reshape(n, rows, cols)
        for device in range(n):
            np.testing.assert_array_equal(got[device], want)

    # The fused matmul: each device's product rounded as `dense_matmul`
    # rounds it with an addend, then summed as the two-shot sums.
    nt = (((1,), (1,)), ((), ()))
    for rows, k, cols in ((16, 256, 2048), (64, 128, 1536)):
        x = jax.random.normal(jax.random.key(1), (n, rows, k), jnp.float32)
        w = jax.random.normal(jax.random.key(2), (cols, k), jnp.float32) / 16
        addend = jax.random.normal(jax.random.key(3), (n, rows, cols), jnp.float32)
        x, w, addend = (a.astype(jnp.bfloat16) for a in (x, w, addend))
        total = 0
        for device in range(n):
            product = jax.lax.dot_general(
                x[device], w, nt, preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            each = product.astype(jnp.float32) + addend[device].astype(jnp.float32)
            total = total + each.astype(jnp.bfloat16).astype(jnp.float32)
        want = _f32(total.astype(jnp.bfloat16))
        kernel = functools.partial(
            all_reduce.matmul_all_reduce_shard,
            axis_name="x",
            num_devices=n,
            collective_id=0,
            interpret=interpret,
        )
        run = _mapped(mesh, kernel, in_specs=(P("x"), P(), P("x")))
        got = run(x.reshape(n * rows, k), w, addend.reshape(n * rows, cols))
        got = _f32(got).reshape(n, rows, cols)
        for device in range(n):
            np.testing.assert_array_equal(got[device], want)


def check_ring(mesh: Mesh, interpret: bool) -> None:
    """The bidirectional ring all-reduce, in one pass and in row chunks."""
    n = N
    # Layouts: [32, 2048] in 16 column blocks of 2 row pieces, [32, 8192] in
    # 16 column blocks of 4 column pieces, [64, 1536] in 4 x 4 blocks and
    # [256, 384] in 16 row blocks, unsplit. With a 400 KiB VMEM budget,
    # [64, 2048] is reduced in 2 row chunks and [64, 4096] in 4, one ring
    # pass each.
    budget = all_reduce.ring_vmem_budget()
    small = 400 * 1024
    cases = (
        (32, 2048, budget),
        (32, 8192, budget),
        (64, 1536, budget),
        (256, 384, budget),
        (64, 2048, small),
        (64, 4096, small),
    )
    assert [all_reduce.ring_layout(r, c, n) for r, c, _ in cases[:4]] == [
        (1, 16, 16, 128, 2),
        (1, 16, 32, 128, 4),
        (4, 4, 16, 384, 1),
        (16, 1, 16, 384, 1),
    ]
    chunks = [all_reduce.ring_chunks(r, c, n, 2, b) for r, c, b in cases]
    assert chunks == [1, 1, 1, 1, 2, 4], chunks
    for rows, cols, vmem_budget in cases:
        x = jax.random.normal(jax.random.key(rows), (n * rows, cols), jnp.float32)
        x = x.astype(jnp.bfloat16)
        want = np.asarray(x.astype(jnp.float32).reshape(n, rows, cols).sum(0))
        kernel = functools.partial(
            all_reduce.all_reduce_ring_shard,
            axis_name="x",
            num_devices=n,
            ring=RING,
            collective_id=0,
            vmem_budget=vmem_budget,
            interpret=interpret,
        )
        got = _f32(_mapped(mesh, kernel)(x)).reshape(n, rows, cols)
        for device in range(n):
            np.testing.assert_array_equal(got[device], got[0])
        _within_hop_rounding(got[0], want)


def _doubled_scatter(x, *, group: int, interpret: bool):
    """The reduce-scatter of `2 * x`, computed in the ring's kernel `2 *
    group` row blocks at a time from `x` in HBM."""
    rows, cols = x.shape
    block = rows // (2 * N)

    def copies(x_hbm, buf0, buf1, sems, starts, slot):
        for i, start in enumerate(starts):
            yield pltpu.make_async_copy(
                x_hbm.at[pl.ds(pl.multiple_of(start, 16), block)],
                (buf0, buf1)[slot].at[pl.ds(i * block, block)],
                sems.at[slot, i],
            )

    def load(*refs, starts, slot):
        for copy in copies(*refs, starts, slot):
            copy.start()

    def prepare(*refs, starts, slot):
        for copy in copies(*refs, starts, slot):
            copy.wait()

    def finish(*refs, slot, out):
        rows_in = (refs[1], refs[2])[slot][...].astype(jnp.float32)
        out[...] = (2 * rows_in).astype(out.dtype)

    return all_reduce.produce_reduce_scatter_ring_shard(
        load,
        prepare,
        finish,
        (x,),
        (pl.BlockSpec(memory_space=pltpu.HBM),),
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        axis_name="x",
        num_devices=N,
        ring=RING,
        collective_id=3,
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=0),
        name="doubled_scatter",
        group=group,
        scratch_shapes=[pltpu.VMEM((2 * group * block, cols), x.dtype)] * 2
        + [pltpu.SemaphoreType.DMA((2, 2 * group))],
        interpret=interpret,
    )


def check_rows(mesh: Mesh, interpret: bool) -> None:
    """The ring reduce-scatter and all-gather over blocks of whole rows.

    Each device's reduce-scatter rows are its two blocks of the sum; the
    all-gather puts every device's rows back in place on all of them, with
    an int32 and an int8 rider tensor's rows too, and `take_ring_rows` takes
    the same rows. A reduce-scatter whose kernel computes its input as the
    ring goes (`produce_reduce_scatter_ring_shard`, 1, 2 and 8 ring steps'
    blocks at a time) gives the same rows bit for bit."""
    n = N
    # Row blocks of 16 rows unsplit, of 32 rows in 8 column pieces and of 64
    # rows in 4 row pieces.
    cases = ((256, 384), (512, 1024), (1024, 256))
    assert [all_reduce.ring_rows_layout(r, c, n) for r, c in cases] == [
        (16, 1, 16, 384, 1),
        (16, 1, 32, 128, 8),
        (16, 1, 16, 256, 4),
    ]
    assert all_reduce.ring_rows_layout(128, 384, n) is None

    def shard(kernel, **kw):
        fn = functools.partial(kernel, axis_name="x", num_devices=n, ring=RING, **kw)
        return _mapped(mesh, fn)

    scatter = shard(
        all_reduce.reduce_scatter_ring_shard, collective_id=0, interpret=interpret
    )
    gather = shard(
        all_reduce.all_gather_ring_shard, collective_id=1, interpret=interpret
    )
    take = shard(all_reduce.take_ring_rows, interpret=interpret)

    def gather_rider(x, rider):
        return all_reduce.all_gather_ring_shard(
            x, "x", n, ring=RING, collective_id=2, interpret=interpret, rider=rider
        )

    pair = _mapped(mesh, gather_rider, (P("x"), P("x")), (P("x"), P("x")))
    for rows, cols in cases:
        x = jax.random.normal(jax.random.key(rows), (n * rows, cols), jnp.float32)
        x = x.astype(jnp.bfloat16)
        want = np.asarray(x.astype(jnp.float32).reshape(n, rows, cols).sum(0))
        height = rows // (2 * n)
        parts = _f32(scatter(x)).reshape(n, 2 * height, cols)
        whole = gather(scatter(x))
        gathered = _f32(whole).reshape(n, rows, cols)
        taken = _f32(take(whole)).reshape(n, 2 * height, cols)
        for device in range(n):
            pos = RING.index(device)
            blocks = ((pos + 1) % n, n + (pos - 1) % n)
            mine = np.concatenate([want[b * height : (b + 1) * height] for b in blocks])
            _within_hop_rounding(parts[device], mine)
            np.testing.assert_array_equal(gathered[device], gathered[0])
            for i, b in enumerate(blocks):
                np.testing.assert_array_equal(
                    gathered[device][b * height : (b + 1) * height],
                    parts[device][i * height : (i + 1) * height],
                )
            np.testing.assert_array_equal(taken[device], parts[device])
        # A rider of the same rows rides the gather's ring steps: int32
        # bits, and int8 where a block is whole int8 tiles of 32 rows.
        riders = [jnp.int32] + ([jnp.int8] if height % 32 == 0 else [])
        for dtype in riders:
            info = jnp.iinfo(dtype)
            rider = jax.random.randint(
                jax.random.key(cols), (rows, 128), info.min, info.max, dtype
            )
            with_rider, gathered_rider = pair(scatter(x), rider)
            np.testing.assert_array_equal(np.asarray(with_rider), np.asarray(whole))
            gathered_rider = np.asarray(gathered_rider).reshape(n, rows, 128)
            local = np.asarray(rider).reshape(n, 2 * height, 128)
            for device in range(n):
                pos = RING.index(device)
                for i, b in enumerate(((pos + 1) % n, n + (pos - 1) % n)):
                    mine = local[device][i * height : (i + 1) * height]
                    for viewer in range(n):
                        np.testing.assert_array_equal(
                            gathered_rider[viewer][b * height : (b + 1) * height],
                            mine,
                        )

    # Group 1 for every layout, and 2 and 8 ring steps' blocks per
    # production for the first.
    for (rows, cols), group in [*((c, 1) for c in cases), (cases[0], 2), (cases[0], 8)]:
        x = jax.random.normal(jax.random.key(rows + 1), (n * rows, cols), jnp.float32)
        x = x.astype(jnp.bfloat16)
        produced = _mapped(
            mesh,
            functools.partial(_doubled_scatter, group=group, interpret=interpret),
        )
        np.testing.assert_array_equal(_f32(produced(x)), _f32(scatter(2 * x)))


CHECKS = {"two_shot": check_two_shot, "ring": check_ring, "rows": check_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=sorted(CHECKS))
    parser.add_argument("--interpret", action="store_true")
    args = parser.parse_args()
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    CHECKS[args.check](mesh, args.interpret)


if __name__ == "__main__":
    main()

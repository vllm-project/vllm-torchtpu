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
"""Benchmark: the Pallas collectives of small tensors against XLA's, on 8 chips.

Four cases over one mesh axis of 8 chips (a TPU v6e-8), bf16:

* `all-reduce` of a decode step's `[T, 3072]` tensor: the two-shot and the
  one-shot `all_reduce_shard` against `lax.psum`.
* `ring all-reduce` of a prefill chunk's `[T, 3072]` tensor:
  `all_reduce_ring_shard` against the two-shot and `lax.psum`, at a `T`
  whose buffers fit the ring's VMEM budget and at one reduced in row chunks.
* `reduce-scatter` of a `[1024, 3072]` tensor: `reduce_scatter_ring_shard`
  against `lax.psum_scatter`.
* `matmul + all-reduce`: `matmul_all_reduce_shard` (the matmul and the
  two-shot in one kernel) against `dense_matmul` followed by the two-shot
  `all_reduce_shard`, at Hy4-Flash's latent MoE up projection (`K` 1,536).

Each arm runs in a loop inside one `shard_map` program; the time per call is
the difference of two loop lengths, so the launch cost cancels. The script
checks each Pallas arm against its reference before timing it.

Run:  python scripts/benchmark_small_collectives.py [--ring 0 2 4 6 7 5 3 1]
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels import dense_matmul
from vllm_torchtpu.kernels.collectives import all_reduce

N = 8
HIDDEN = 3072
MOE_INTERMEDIATE = 1536


def mapped(mesh: Mesh, fn: Callable[..., jax.Array]) -> Callable[..., jax.Array]:
    """`fn` on each chip's block of every (stacked) argument."""
    return jax.jit(
        jax.shard_map(fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False)
    )


def per_call_us(
    mesh: Mesh,
    fn: Callable[..., jax.Array],
    args: tuple[jax.Array, ...],
    lengths: tuple[int, int],
    reps: int,
) -> float:
    """Time per call of `fn(*args)` on each chip, from loops of `lengths`
    calls in one program. Each call's first input carries a zero taken from
    the previous call's output, so XLA can't hoist the call."""

    def looped(n):
        def per_chip(c, *rest):
            def step(_, c):
                out = fn(c, *rest)
                return c.at[0, 0].add((out[0, 0] * 0).astype(c.dtype))

            return jax.lax.fori_loop(0, n, step, c)

        return mapped(mesh, per_chip)

    medians = []
    for length in lengths:
        run = looped(length)
        jax.block_until_ready(run(*args))
        samples = []
        for _ in range(reps):
            start = time.perf_counter()
            jax.block_until_ready(run(*args))
            samples.append(time.perf_counter() - start)
        medians.append(statistics.median(samples))
    return (medians[1] - medians[0]) / (lengths[1] - lengths[0]) * 1e6


def stacked(key: jax.Array, *shape: int) -> jax.Array:
    """Each chip's `shape` array, stacked along the first dimension."""
    return jax.random.normal(key, (N * shape[0], *shape[1:]), jnp.bfloat16)


def check_sum(got: np.ndarray, x: jax.Array) -> None:
    """`got` holds every chip's copy of the sum of the chips' blocks of `x`.

    Two bf16 sums of the same N terms in different orders differ by up to
    the bound of recursive summation, N * u * sum(|x_i|) with bf16's unit
    roundoff u = 2**-8, where the terms cancel too. So each arm is checked
    against the float32 sum within that bound, not against another arm."""
    blocks = np.asarray(x, np.float32).reshape(N, -1, x.shape[-1])
    exact = np.tile(blocks.sum(0), (N, 1))
    bound = np.tile(N * 2.0**-8 * np.abs(blocks).sum(0), (N, 1))
    excess = np.abs(got - exact) - bound
    assert (excess <= 0).all(), (
        f"{(excess > 0).sum()} values exceed the bf16 summation bound"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--ring-rows", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--scatter-rows", type=int, default=1024)
    parser.add_argument(
        "--ring",
        nargs=N,
        type=int,
        default=[0, 2, 4, 6, 7, 5, 3, 1],
        help="the chips in link order (default: a TPU v6e-8's 2 x 4 grid)",
    )
    parser.add_argument("--lengths", nargs=2, type=int, default=[100, 300])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()
    if all_reduce.ring_rows_layout(args.scatter_rows, HIDDEN, N) is None:
        parser.error(f"--scatter-rows {args.scatter_rows} doesn't split {2 * N} ways")
    devices = jax.devices()
    assert len(devices) >= N, f"needs {N} chips, have {len(devices)}"
    print(f"devices: {N} x {devices[0].device_kind}")
    mesh = Mesh(np.array(devices[:N]), ("x",))
    ring = tuple(args.ring)
    lengths = tuple(args.lengths)
    common = dict(axis_name="x", num_devices=N)
    key = jax.random.key(0)
    results = []

    def record(case, shape, timings, check):
        results.append({"case": case, "shape": shape, **timings, "check": check})
        cells = ", ".join(
            f"{k.removesuffix('_us')} {v:7.2f} us" for k, v in timings.items()
        )
        print(f"{case:20s} {str(shape):18s} {cells}  ({check})")

    def time_arms(arms, arm_args):
        return {
            f"{name}_us": round(per_call_us(mesh, fn, arm_args, lengths, args.reps), 2)
            for name, fn in arms
        }

    for rows in args.rows:
        x = stacked(jax.random.fold_in(key, rows), rows, HIDDEN)
        arms = (
            (
                "two_shot",
                functools.partial(
                    all_reduce.all_reduce_shard,
                    oneshot=False,
                    collective_id=0,
                    **common,
                ),
            ),
            (
                "one_shot",
                functools.partial(
                    all_reduce.all_reduce_shard, oneshot=True, collective_id=0, **common
                ),
            ),
            ("xla", lambda c: jax.lax.psum(c, "x")),
        )
        got = [np.asarray(mapped(mesh, fn)(x), np.float32) for _, fn in arms]
        np.testing.assert_array_equal(got[0], got[1])
        for g in got:
            check_sum(g, x)
        record(
            "all-reduce",
            (rows, HIDDEN),
            time_arms(arms, (x,)),
            "two-shot == one-shot; every arm within the bf16 summation bound "
            "of the exact sum",
        )

    for rows in args.ring_rows:
        x = stacked(jax.random.fold_in(key, rows + 3), rows, HIDDEN)
        chunks = all_reduce.ring_chunks(rows, HIDDEN, N, 2)
        arms = (
            (
                "ring",
                functools.partial(
                    all_reduce.all_reduce_ring_shard,
                    ring=ring,
                    collective_id=0,
                    **common,
                ),
            ),
            (
                "two_shot",
                functools.partial(
                    all_reduce.all_reduce_shard,
                    oneshot=False,
                    collective_id=0,
                    **common,
                ),
            ),
            ("xla", lambda c: jax.lax.psum(c, "x")),
        )
        for _, fn in arms:
            check_sum(np.asarray(mapped(mesh, fn)(x), np.float32), x)
        record(
            "ring all-reduce",
            (rows, HIDDEN),
            time_arms(arms, (x,)),
            f"{chunks} ring pass(es); every arm within the bf16 summation "
            "bound of the exact sum",
        )

    rows = args.scatter_rows
    x = stacked(jax.random.fold_in(key, rows + 1), rows, HIDDEN)
    ring_scatter = functools.partial(
        all_reduce.reduce_scatter_ring_shard, ring=ring, collective_id=0, **common
    )
    ring_gather = functools.partial(
        all_reduce.all_gather_ring_shard, ring=ring, collective_id=1, **common
    )
    round_trip = np.asarray(
        mapped(mesh, lambda c: ring_gather(ring_scatter(c)))(x), np.float32
    )
    total = np.asarray(mapped(mesh, lambda c: jax.lax.psum(c, "x"))(x), np.float32)
    check_sum(round_trip, x)
    check_sum(total, x)
    arms = (
        ("ring", ring_scatter),
        (
            "xla",
            lambda c: jax.lax.psum_scatter(c, "x", scatter_dimension=0, tiled=True),
        ),
    )
    record(
        "reduce-scatter",
        (rows, HIDDEN),
        time_arms(arms, (x,)),
        "ring scatter then ring gather, and psum, within the bf16 summation "
        "bound of the exact sum",
    )

    for rows in args.rows:
        k = jax.random.split(jax.random.fold_in(key, rows + 2), 3)
        x = stacked(k[0], rows, MOE_INTERMEDIATE)
        w = jnp.tile(
            jax.random.normal(k[1], (HIDDEN, MOE_INTERMEDIATE), jnp.bfloat16) / 32,
            (N, 1),
        )
        addend = stacked(k[2], rows, HIDDEN)

        def separate(x, w, addend):
            product = dense_matmul.dense_matmul(x, w, addend)
            return all_reduce.all_reduce_shard(
                product, oneshot=False, collective_id=0, **common
            )

        fused = functools.partial(
            all_reduce.matmul_all_reduce_shard, collective_id=0, **common
        )
        arms = (("fused", fused), ("separate", separate))
        got = [np.asarray(mapped(mesh, fn)(x, w, addend), np.float32) for _, fn in arms]
        np.testing.assert_array_equal(got[0], got[1])
        record(
            "matmul + all-reduce",
            (rows, MOE_INTERMEDIATE, HIDDEN),
            time_arms(arms, (x, w, addend)),
            "fused == separate, bit for bit",
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

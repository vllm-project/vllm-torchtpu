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
"""Benchmark: a gated MLA output with its all-reduce in the same kernel.

A gated MLA layer's output projection ends in an all-reduce over the chips
that hold its heads. Three arms on 8 chips (a TPU v6e-8), bf16:

* `fused`    -- `mla_gated_output_all_reduce_shard`: the output and the
  two-shot all-reduce in one kernel, which enters the all-reduce's barrier
  at its start and sends the result from VMEM.
* `separate` -- `mla_gated_output`, then the two-shot `all_reduce_shard`.
* `xla`      -- `mla_gated_output`, then `lax.psum`.

For longer steps under sequence parallelism, three more arms end in a
reduce-scatter instead:

* `fused`    -- `mla_gated_output_reduce_scatter_shard`: the output computed
  in the ring's kernel, each ring step's rows while the previous step's sums
  cross the links.
* `separate` -- `mla_gated_output`, then `reduce_scatter_ring_shard`.
* `xla`      -- `mla_gated_output`, then `lax.psum_scatter`.

The defaults are Hy4-Flash's (hidden 3,072, latent 512, value head 256) at
TP=8: 8 heads a chip in its sliding-window layers and 4 in its DSA layers,
at a decode step's 16 tokens and at 128, the most the two-shot reduces, and
the reduce-scatter at 1,024 and 2,048 tokens.
Each arm runs in a loop inside one `shard_map` program; the time per call is
the difference of two loop lengths, so the launch cost cancels. The script
checks that `fused` and `separate` agree bit for bit before timing.

Run:  python scripts/benchmark_mla_gated_output.py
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

from vllm_torchtpu.kernels.collectives import all_reduce
from vllm_torchtpu.kernels.mla import gated_output

N = 8
HIDDEN = 3072
LATENT = 512
V_DIM = 256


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
                return c.at[(0,) * c.ndim].add((out[0, 0] * 0).astype(c.dtype))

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


def stacked_args(tokens: int, heads: int, seed: int) -> tuple[jax.Array, ...]:
    """Each chip's `mla_gated_output` arguments, stacked along their first
    dimension."""
    rng = np.random.default_rng(seed)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    width = heads * V_DIM
    return (
        array(N * tokens, heads, LATENT),
        array(N * tokens, HIDDEN),
        array(N * heads, LATENT, V_DIM, scale=LATENT**-0.5),
        array(N * width, HIDDEN, scale=HIDDEN**-0.5),
        array(N * HIDDEN, width, scale=width**-0.5),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["16x8", "16x4", "128x8"],
        help="TOKENSxHEADS (heads a chip)",
    )
    parser.add_argument(
        "--scatter-cases",
        nargs="+",
        default=["1024x8", "1024x4", "2048x8"],
        help="TOKENSxHEADS for the reduce-scatter arms",
    )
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
    devices = jax.devices()
    assert len(devices) >= N, f"needs {N} chips, have {len(devices)}"
    print(f"devices: {N} x {devices[0].device_kind}")
    mesh = Mesh(np.array(devices[:N]), ("x",))
    common = dict(axis_name="x", num_devices=N, collective_id=0)

    def separate(*a):
        out = gated_output.mla_gated_output(*a)
        return all_reduce.all_reduce_shard(out, oneshot=False, **common)

    def xla(*a):
        return jax.lax.psum(gated_output.mla_gated_output(*a), "x")

    arms = (
        (
            "fused",
            functools.partial(gated_output.mla_gated_output_all_reduce_shard, **common),
        ),
        ("separate", separate),
        ("xla", xla),
    )
    results = []
    for case in args.cases:
        tokens, heads = (int(v) for v in case.split("x"))
        stack = stacked_args(tokens, heads, seed=tokens + heads)
        got = [np.asarray(mapped(mesh, fn)(*stack), np.float32) for _, fn in arms[:2]]
        np.testing.assert_array_equal(got[0], got[1])
        row = {"tokens": tokens, "heads": heads, "collective": "all-reduce"}
        for name, fn in arms:
            row[f"{name}_us"] = round(
                per_call_us(mesh, fn, stack, tuple(args.lengths), args.reps), 2
            )
        results.append(row)
        print(
            f"{tokens:4d} tokens x {heads} heads: fused {row['fused_us']:7.2f} us, "
            f"separate {row['separate_us']:7.2f} us, xla {row['xla_us']:7.2f} us "
            f"(fused == separate, bit for bit)"
        )
    ring = dict(axis_name="x", num_devices=N, ring=tuple(args.ring))

    def separate_scatter(*a):
        out = gated_output.mla_gated_output(*a)
        return all_reduce.reduce_scatter_ring_shard(out, collective_id=0, **ring)

    def xla_scatter(*a):
        out = gated_output.mla_gated_output(*a)
        return jax.lax.psum_scatter(out, "x", scatter_dimension=0, tiled=True)

    scatter_arms = (
        (
            "fused",
            functools.partial(
                gated_output.mla_gated_output_reduce_scatter_shard,
                collective_id=1,
                **ring,
            ),
        ),
        ("separate", separate_scatter),
        ("xla", xla_scatter),
    )
    for case in args.scatter_cases:
        tokens, heads = (int(v) for v in case.split("x"))
        stack = stacked_args(tokens, heads, seed=tokens * heads)
        got = [
            np.asarray(mapped(mesh, fn)(*stack), np.float32)
            for _, fn in scatter_arms[:2]
        ]
        np.testing.assert_array_equal(got[0], got[1])
        row = {"tokens": tokens, "heads": heads, "collective": "reduce-scatter"}
        for name, fn in scatter_arms:
            row[f"{name}_us"] = round(
                per_call_us(mesh, fn, stack, tuple(args.lengths), args.reps), 2
            )
        results.append(row)
        print(
            f"{tokens:4d} tokens x {heads} heads, reduce-scatter: fused "
            f"{row['fused_us']:7.2f} us, separate {row['separate_us']:7.2f} us, "
            f"xla {row['xla_us']:7.2f} us (fused == separate, bit for bit)"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

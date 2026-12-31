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
"""Benchmark: routing weights into sorted order under EP, by sort or scatter.

Under expert parallelism `fused_moe_gmm` holds `argsort_revert_indices`, each
route's position in expert order (a permutation), and needs the routing
weights in that order. Two ways give the same array:

* `scatter` -- `zeros.at[perm].set(weights)`, XLA's TensorCore scatter.
* `sort`    -- `lax.sort((perm, weights), num_keys=1)`, what the layer runs.

A route count is tokens times experts per token (Hy4-Flash: 16), so 16,384
routes are a step of 1,024 tokens and 64 a decode step of 4. The layer sorts
bf16 weights by default and f32 ones under `tpu_moe_topk_weights_float32`.
Each arm runs in a loop inside one program; the time per call is the
difference of two loop lengths, so the launch cost cancels. The script
checks that both arms agree.

Run:  python scripts/benchmark_ep_route_sort.py [--routes 64 16384 ...]
      [--dtypes bfloat16 float32]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np


def scatter(perm: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.zeros_like(weights).at[perm].set(weights)


def sort(perm: jax.Array, weights: jax.Array) -> jax.Array:
    return jax.lax.sort((perm, weights), num_keys=1, is_stable=False)[1]


def per_call_us(
    fn: Callable[[jax.Array, jax.Array], jax.Array],
    perm: jax.Array,
    weights: jax.Array,
    lengths: tuple[int, int],
    reps: int,
) -> float:
    """Time per call of `fn`, from loops of `lengths` calls in one program.

    Each call takes the previous call's output, so XLA can't hoist it."""
    medians = []
    for length in lengths:
        loop = jax.jit(
            lambda p, w, n=length: jax.lax.fori_loop(0, n, lambda _, c: fn(p, c), w)
        )
        jax.block_until_ready(loop(perm, weights))
        samples = []
        for _ in range(reps):
            start = time.perf_counter()
            jax.block_until_ready(loop(perm, weights))
            samples.append(time.perf_counter() - start)
        medians.append(statistics.median(samples))
    return (medians[1] - medians[0]) / (lengths[1] - lengths[0]) * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes",
        nargs="+",
        type=int,
        default=[64, 256, 1024, 2048, 4096, 16384, 32768],
    )
    parser.add_argument(
        "--dtypes", nargs="+", default=["bfloat16", "float32"], help="weight dtypes"
    )
    parser.add_argument("--lengths", nargs=2, type=int, default=[100, 300])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()
    device = jax.devices()[0].device_kind
    print(f"device: {device}")
    rows = []
    for dtype in args.dtypes:
        for routes in args.routes:
            rng = np.random.default_rng(routes)
            perm = jnp.asarray(rng.permutation(routes), jnp.int32)
            weights = jnp.asarray(rng.random(routes), dtype)
            np.testing.assert_array_equal(
                np.asarray(sort(perm, weights)), np.asarray(scatter(perm, weights))
            )
            row = {"routes": routes, "dtype": dtype}
            for name, fn in (("scatter", scatter), ("sort", sort)):
                row[f"{name}_us"] = round(
                    per_call_us(fn, perm, weights, tuple(args.lengths), args.reps), 2
                )
            rows.append(row)
            print(
                f"{dtype:8s} routes {routes:6d}: scatter {row['scatter_us']:8.2f} us, "
                f"sort {row['sort_us']:8.2f} us"
            )
    if args.out:
        settings = {"device_kind": device, "lengths": args.lengths, "reps": args.reps}
        with open(args.out, "w") as f:
            json.dump({"settings": settings, "results": rows}, f, indent=1)


if __name__ == "__main__":
    main()

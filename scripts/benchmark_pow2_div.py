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
"""Benchmark: int32 floor division by a power of two in a Pallas TPU kernel,
`//` against `pow2_div.floor_div`.

One kernel runs a loop of dependent scalar divisions on an SMEM int32:
`acc = acc // d + c + i`, or the same with `floor_div(acc, d)`. The time per
iteration is the slope between two loop lengths (20,000 and 120,000
iterations, the median of 7 runs each), so the launch cost cancels. The script
checks that both forms give the same results before it prints the times.

Run:  python scripts/benchmark_pow2_div.py [--divisor 4]
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import time

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.pow2_div import floor_div

LENGTHS = (20_000, 120_000)


def _loop_kernel(x_ref, o_ref, *, n: int, d: int, shift: bool):
    def body(i, acc):
        q = floor_div(acc, d) if shift else acc // d
        return q + x_ref[0] + i

    o_ref[0] = jax.lax.fori_loop(0, n, body, x_ref[1])


def _loop(n: int, d: int, shift: bool):
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return jax.jit(
        pl.pallas_call(
            functools.partial(_loop_kernel, n=n, d=d, shift=shift),
            in_specs=[smem],
            out_specs=smem,
            out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    )


def ns_per_iteration(d: int, shift: bool, reps: int) -> tuple[float, list[int]]:
    """The time of one loop iteration, and the loop's results."""
    x = jnp.asarray([12345, -987654321], jnp.int32)
    medians, results = [], []
    for n in LENGTHS:
        f = _loop(n, d, shift)
        results.append(int(jax.block_until_ready(f(x))[0]))
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            jax.block_until_ready(f(x))
            times.append(time.perf_counter() - t)
        medians.append(statistics.median(times))
    slope = (medians[1] - medians[0]) / (LENGTHS[1] - LENGTHS[0])
    return slope * 1e9, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--divisor", type=int, default=4)
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    print(f"device: {jax.devices()[0].device_kind}, jax {jax.__version__}")
    slash, slash_out = ns_per_iteration(args.divisor, False, args.reps)
    shift, shift_out = ns_per_iteration(args.divisor, True, args.reps)
    assert slash_out == shift_out, (slash_out, shift_out)
    print(
        json.dumps(
            {
                "divisor": args.divisor,
                "ns_per_iteration_floor_divide": round(slash, 2),
                "ns_per_iteration_floor_div": round(shift, 2),
            }
        )
    )


if __name__ == "__main__":
    main()

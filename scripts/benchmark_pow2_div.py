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

One kernel runs a loop of dependent scalar divisions on an SMEM int32, once
with a dividend that stays negative (`acc = acc // d - c - i` from a
negative start) and once with one that stays positive (`acc = acc // d + c
+ i` from a positive start): the quotient has the dividend's sign and
`c + i > 0`, so neither loop changes sign. The time per iteration is the
slope between two loop lengths (20,000 and 120,000 iterations, the median of
7 runs each), so the launch cost cancels.

Before it times them, the script checks both forms one value at a time in a
kernel: the int32 values from -4,096 to 4,095, 8,192 random ones and the
int32 extremes. Every quotient and remainder must match numpy's floor
division.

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
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.pow2_div import floor_div, floor_mod

LENGTHS = (20_000, 120_000)
SMEM = pl.BlockSpec(memory_space=pltpu.SMEM)


def _loop_kernel(x_ref, o_ref, *, n: int, d: int, shift: bool, sign: int):
    def body(i, acc):
        q = floor_div(acc, d) if shift else acc // d
        return q + sign * (x_ref[0] + i)

    o_ref[0] = jax.lax.fori_loop(0, n, body, x_ref[1])


def _loop(n: int, d: int, shift: bool, sign: int):
    return jax.jit(
        pl.pallas_call(
            functools.partial(_loop_kernel, n=n, d=d, shift=shift, sign=sign),
            in_specs=[SMEM],
            out_specs=SMEM,
            out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    )


def ns_per_iteration(d: int, shift: bool, sign: int, reps: int) -> tuple[float, int]:
    """The time of one loop iteration, and the long loop's result."""
    x = jnp.asarray([12345, sign * 987654321], jnp.int32)
    medians = []
    for n in LENGTHS:
        f = _loop(n, d, shift, sign)
        result = int(jax.block_until_ready(f(x))[0])
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            jax.block_until_ready(f(x))
            times.append(time.perf_counter() - t)
        medians.append(statistics.median(times))
    slope = (medians[1] - medians[0]) / (LENGTHS[1] - LENGTHS[0])
    return slope * 1e9, result


def _each_kernel(x_ref, q_ref, slash_ref, r_ref, mod_ref, *, d: int):
    def body(i, carry):
        v = x_ref[i]
        q_ref[i] = floor_div(v, d)
        slash_ref[i] = v // d
        r_ref[i] = floor_mod(v, d)
        mod_ref[i] = v % d
        return carry

    jax.lax.fori_loop(0, x_ref.shape[0], body, 0)


def check_each_value(d: int) -> int:
    """Both forms' quotient and remainder of every value against numpy's;
    returns how many values it checked."""
    info = np.iinfo(np.int32)
    values = np.concatenate(
        [
            np.array([info.min, info.min + 1, info.max - 1, info.max], np.int32),
            np.arange(-4096, 4096, dtype=np.int32),
            np.random.default_rng(0).integers(
                info.min, info.max, 8192, dtype=np.int32, endpoint=True
            ),
        ]
    )
    out = jax.ShapeDtypeStruct(values.shape, jnp.int32)
    f = pl.pallas_call(
        functools.partial(_each_kernel, d=d),
        in_specs=[SMEM],
        out_specs=[SMEM] * 4,
        out_shape=[out] * 4,
    )
    q, slash, r, mod = (np.asarray(a) for a in jax.jit(f)(jnp.asarray(values)))
    want_q, want_r = np.floor_divide(values, d), np.remainder(values, d)
    for name, got, want in (
        ("floor_div", q, want_q),
        ("//", slash, want_q),
        ("floor_mod", r, want_r),
        ("%", mod, want_r),
    ):
        bad = np.flatnonzero(got != want)
        assert bad.size == 0, (name, values[bad[:4]], got[bad[:4]], want[bad[:4]])
    return int(values.size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--divisor", type=int, default=4)
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    d = args.divisor
    if not 2 <= d <= 2**30 or d & (d - 1):
        parser.error(f"--divisor must be a power of two from 2 to 2**30, got {d}")
    if args.reps < 1:
        parser.error(f"--reps must be at least 1, got {args.reps}")
    print(f"device: {jax.devices()[0].device_kind}, jax {jax.__version__}")
    result = {"divisor": d, "values_checked": check_each_value(d)}
    for sign, name in ((-1, "negative"), (1, "positive")):
        slash, slash_out = ns_per_iteration(d, False, sign, args.reps)
        shift, shift_out = ns_per_iteration(d, True, sign, args.reps)
        assert slash_out == shift_out, (name, slash_out, shift_out)
        result[f"{name}_dividends"] = {
            "ns_per_iteration_floor_divide": round(slash, 2),
            "ns_per_iteration_floor_div": round(shift, 2),
        }
    print(json.dumps(result))


if __name__ == "__main__":
    main()

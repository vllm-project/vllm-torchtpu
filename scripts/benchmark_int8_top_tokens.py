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
"""Benchmark: a drafter's greedy token from one lm_head shard, XLA vs int8.

A drafter that picks greedy draft tokens needs each row's largest logit over
its chip's vocabulary shard. Two ways, on one chip:

* `xla`  -- the bf16 matmul `x @ w.T` in f32, then max and argmax.
* `int8` -- `int8_top_tokens` over the shard quantized once by
  `quantize_rows` (int8 rows, one f32 scale per row), in one kernel.

The default shard is Hy4-Flash's at TP=8: 120,832 / 8 = 15,104 rows of
3,072 (92.8 MB in bf16). Each arm runs in a loop inside one program; the
time per call is the difference of two loop lengths, so the launch cost
cancels. The script also reports how often the two pick the same token.

Run:  python scripts/benchmark_int8_top_tokens.py [--rows 8 16 64]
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

from vllm_torchtpu.kernels.int8_top_tokens import int8_top_tokens, quantize_rows


def per_call_us(
    fn: Callable[..., tuple[jax.Array, jax.Array]],
    x: jax.Array,
    weights: tuple[jax.Array, ...],
    lengths: tuple[int, int],
    reps: int,
) -> float:
    """Time per call of `fn`, from loops of `lengths` calls in one program.

    Each call's input carries a zero taken from the previous call's output,
    so XLA can't hoist the call out of the loop."""

    def loop(v, ws, n):
        def step(_, c):
            top, _ = fn(c, *ws)
            return c.at[0, 0].add((top[0, 0] * 0).astype(c.dtype))

        return jax.lax.fori_loop(0, n, step, v)

    medians = []
    for length in lengths:
        run = jax.jit(loop, static_argnums=2)
        jax.block_until_ready(run(x, weights, length))
        samples = []
        for _ in range(reps):
            start = time.perf_counter()
            jax.block_until_ready(run(x, weights, length))
            samples.append(time.perf_counter() - start)
        medians.append(statistics.median(samples))
    return (medians[1] - medians[0]) / (lengths[1] - lengths[0]) * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[8, 16, 64])
    parser.add_argument("--vocab-rows", type=int, default=120832 // 8)
    parser.add_argument("--hidden", type=int, default=3072)
    parser.add_argument("--lengths", nargs=2, type=int, default=[100, 300])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()
    print(f"device: {jax.devices()[0].device_kind}")
    keys = jax.random.split(jax.random.key(0), 2)
    w = jax.random.normal(keys[0], (args.vocab_rows, args.hidden), jnp.bfloat16)
    w = (w * args.hidden**-0.5).astype(jnp.bfloat16)
    wq, scale = jax.jit(quantize_rows)(w)
    print(f"shard: {args.vocab_rows} x {args.hidden} bf16, {w.size * 2 / 1e6:.1f} MB")

    def xla(x, w):
        logits = jnp.dot(x, w.T, preferred_element_type=jnp.float32)
        top = jnp.max(logits, axis=1, keepdims=True)
        return top, jnp.argmax(logits, axis=1, keepdims=True).astype(jnp.int32)

    def int8(x, wq, scale):
        return int8_top_tokens(x, wq, scale)

    arms = (("xla", xla, (w,)), ("int8", int8, (wq, scale)))

    rows_out = []
    for rows in args.rows:
        x = jax.random.normal(
            jax.random.fold_in(keys[1], rows), (rows, args.hidden), jnp.bfloat16
        )
        picks = [np.asarray(jax.jit(fn)(x, *ws)[1]) for _, fn, ws in arms]
        same = int(np.sum(picks[0] == picks[1]))
        row = {"rows": rows, "same_token": same}
        for name, fn, ws in arms:
            row[f"{name}_us"] = round(
                per_call_us(fn, x, ws, tuple(args.lengths), args.reps), 2
            )
        rows_out.append(row)
        print(
            f"rows {rows:4d}: xla {row['xla_us']:8.2f} us, "
            f"int8 {row['int8_us']:8.2f} us; "
            f"same token on {same} of {rows} rows"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows_out, f, indent=1)


if __name__ == "__main__":
    main()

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
"""The MLA q rope of a raw 128-lane head tail, shared by the Pallas kernels
that apply it (the sparse attention kernel's in-kernel rope and the fused
q_b_proj + absorb epilogue), so both produce the same bits."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu


def rope_q_rows(
    x: jax.Array, c: jax.Array, s: jax.Array, fault: str | None = None
) -> jax.Array:
    """NeoX rope of the q_pe lanes of raw head tails, as `[q_pe | 0]` (Pallas).

    `x` is `[rows, 128]`: lanes 128:256 of raw q heads (q_nope[128:192] at
    lanes 0:64, q_pe at 64:128). `c`, `s` are f32, broadcastable to `x`, with
    C = [cos, cos, cos, cos] and S = [-sin, sin, -sin, sin] of each row's
    position (`mla_q_rope_table`'s rows: every 64 lanes the same).
    Returns `[rows, 128]` in x's dtype: the roped q_pe in lanes 0:64, zeros in
    64:128 -- exactly `pad(concat(o1, o2))` with o1 = x1*cos - x2*sin,
    o2 = x2*cos + x1*sin. XLA on TPU evaluates that bf16 expression op by op --
    each product is rounded to bf16 before the add (measured: 0 of 131k
    elements differ, vs 32 % for a single rounding of the f32 sum) -- so this
    does the same.
    """
    xf = x.astype(jnp.float32)
    lane = lax.broadcasted_iota(jnp.int32, xf.shape, 1)
    # Built in the output lanes 0:64 directly: C and S repeat every 64 lanes,
    # so x1 = x[64:96] and x2 = x[96:128] are rolled into place with their
    # rotation (64 for x, 32 / 96 for rot(x)). Every roll reads x, none a
    # product: the lane rotations of a block of rows issue back to back on
    # the XLU instead of each waiting for the previous block's arithmetic.
    lo, hi = (96, 32) if fault == "rope_swap" else (32, 96)
    # rot(x)[0:32] = x2 (roll by 32); rot(x)[32:64] = x1 (roll by 96).
    rot = jnp.where(lane < 32, pltpu.roll(xf, lo, 1), pltpu.roll(xf, hi, 1))
    xs = pltpu.roll(xf, 64, 1)
    if fault == "skip_q_rope":
        r = xs
    elif fault == "rope_f32":
        # Positive control: one rounding of the f32 sum (excess precision).
        r = xs * c + rot * s
    else:
        # Each product rounded to x's dtype, then the add (rounded below).
        a = (xs * c).astype(x.dtype).astype(jnp.float32)
        b = (rot * s).astype(x.dtype).astype(jnp.float32)
        r = a + b
    return jnp.where(lane < 64, r, 0.0).astype(x.dtype)

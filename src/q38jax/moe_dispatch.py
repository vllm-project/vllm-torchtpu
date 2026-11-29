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
"""MoE slab dispatch without a SparseCore scatter (Pallas, TensorCore).

Each source sorts its packed token words by slot before the routing exchange
(sort_by_slot), so a destination's slab runs, (slot, source) in token order, are
contiguous pieces of the gathered lists (assemble_slab). The slab scatter they replace
was a SparseCore op queued behind the wire all-gather on the same in-order queue, so it
always ran after the all-gather, on the expert kernel's critical path.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.baseline_kernels.moe.host import interpret_params

LANES = 128


def _sort_kernel(pos_ref, val_ref, out_ref, *, topk: int):
    half = val_ref.shape[0] // 2

    def zero(i, _):
        out_ref[i] = 0
        return 0

    lax.fori_loop(2 * half * topk, out_ref.shape[0], zero, 0)

    def token(i, _):  # tokens i and i + half: one SMEM load per two places
        v0, v1 = val_ref[i], val_ref[i + half]
        for k in range(topk):
            p = pos_ref[i * topk + k]
            out_ref[p & 0xFFFF] = v0
            out_ref[jnp.right_shift(p, 16)] = v1
        return 0

    lax.fori_loop(0, half, token, 0, unroll=4)


def sort_by_slot(pos: jax.Array, packed: jax.Array, length: int) -> jax.Array:
    """out[pos[t * K + k]] = packed[t] for pos [t * K] (token-major) a permutation of
    [0, t * K) (the pair's place in (slot, token) order); out [length] i32, zero past
    t * K."""
    t = packed.shape[0]
    n = pos.shape[0]
    if n % t or t % 2 or length < n or n > 1 << 16:
        raise ValueError(
            f"sort_by_slot: pos {pos.shape}, packed {packed.shape}, length {length}"
        )
    p = jnp.clip(pos, 0, n - 1).astype(jnp.int32)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        functools.partial(_sort_kernel, topk=n // t),
        in_specs=[smem, smem],
        out_specs=smem,
        out_shape=jax.ShapeDtypeStruct((length,), jnp.int32),
        name="moe_sort_pairs",
        interpret=interpret_params(),
    )(p[: n // 2] | jnp.left_shift(p[n // 2 :], 16), packed.astype(jnp.int32))


def _copy_chunk(lists_ref, buf, a, b, m):
    """buf (flat) [b, b + m) = lists_ref (flat) [a, a + m), m <= 128."""
    lane = lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    ra, la = jnp.right_shift(a, 7), a & (LANES - 1)
    rb, lb = jnp.right_shift(b, 7), b & (LANES - 1)
    sh = (lb - la) & (LANES - 1)  # lane i of w = list element a + ((i - lb) mod 128)
    w = jnp.where(
        ((lane - lb) & (LANES - 1)) < LANES - la,
        pltpu.roll(lists_ref[pl.ds(ra, 1), :], sh, 1),
        pltpu.roll(lists_ref[pl.ds(ra + 1, 1), :], sh, 1),
    )
    pltpu.store(buf.at[pl.ds(rb, 1), :], w, mask=(lane >= lb) & (lane < lb + m))
    pltpu.store(buf.at[pl.ds(rb + 1, 1), :], w, mask=lane < lb + m - LANES)


def _assemble_kernel(src_ref, dst_ref, cnt_ref, lists_ref, out_ref, buf, long_ref):
    buf[...] = jnp.zeros(buf.shape, jnp.int32)

    # Every run's first 128 elements (independent runs: unrolled so their latencies
    # overlap); runs longer than that are listed for the second pass.
    def first(r, nlong):
        n = cnt_ref[r]
        _copy_chunk(lists_ref, buf, src_ref[r], dst_ref[r], jnp.minimum(n, LANES))
        long_ref[nlong] = r
        return nlong + (n > LANES).astype(jnp.int32)

    nlong = lax.fori_loop(0, cnt_ref.shape[0], first, jnp.int32(0), unroll=8)

    def rest(i, _):
        r = long_ref[i]
        a0, b0, n = src_ref[r], dst_ref[r], cnt_ref[r]

        def chunk(c, _):
            o = c * LANES
            _copy_chunk(lists_ref, buf, a0 + o, b0 + o, jnp.minimum(n - o, LANES))
            return 0

        lax.fori_loop(1, (n + LANES - 1) // LANES, chunk, 0)
        return 0

    lax.fori_loop(0, nlong, rest, 0)
    out_ref[...] = buf[: out_ref.shape[0], :]


def assemble_slab(
    lists: jax.Array, src: jax.Array, dst: jax.Array, cnt: jax.Array, length: int
) -> jax.Array:
    """Slab [length] i32 (zero outside the runs): run r copies lists' elements
    [src[r], src[r] + cnt[r]) to [dst[r], dst[r] + cnt[r]).

    lists [R, 128] i32 is read flat; every source run must end at least one row before
    its end (a run's last row is read with the row after it).
    """
    if length % LANES or lists.shape[1] != LANES:
        raise ValueError(f"assemble_slab: lists {lists.shape}, length {length}")
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    rows = length // LANES
    out = pl.pallas_call(
        _assemble_kernel,
        in_specs=[smem, smem, smem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((rows, LANES), jnp.int32),
        scratch_shapes=[
            pltpu.VMEM((rows + 1, LANES), jnp.int32),
            pltpu.SMEM((cnt.shape[0],), jnp.int32),
        ],
        name="moe_assemble_slab",
        interpret=interpret_params(),
    )(src.astype(jnp.int32), dst.astype(jnp.int32), cnt.astype(jnp.int32), lists)
    return out.reshape(-1)

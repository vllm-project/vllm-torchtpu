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
"""Routed experts of one TP rank at decode, as one weight-streaming pallas_call.

Every rank holds a W-column slice of all E experts (up [E, H, W], down
[E, W, H]) and computes every routed pair on it; the caller's all-reduce sums
the ranks' partials. A decode batch hits most experts with one to a few rows
each, so the cost is reading each hit expert's slice once: the kernel compacts
the hit experts from topk_ids (scalar prefetch) and streams their slices
through a ring of VMEM slots, copies issued ahead of compute, multiplying all
T rows of x per expert and keeping each row's own routing weight.

Numerics: as the unquantized gmm_v2 path with relu2_no_mul, the up product
rounds to bf16 before relu^2 and the activation rounds to bf16; unlike it, the
routing weight scales the activation (rounded to bf16) instead of the down
product, and the sum over a token's experts accumulates in f32 and rounds once.
Experts are software-pipelined (up product of the next expert beside the down
product of this one) so both MXUs push weights at once; the kernel then runs at
the copy rate.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROW_BUCKETS = (16, 32, 64)
# Weight ring depth: two slots are being read (one expert's up product, the
# previous one's down product), so num_buffers - 2 experts' copies run ahead.
# 5 and 6 measured no faster than 4 at T=16/32/64 with Nemotron-3-Nano shapes.
NUM_BUFFERS = 4
# Output columns per down-projection chunk; bounds the live f32 product
# ([64, 384] f32 at the largest row bucket). Hidden must be a multiple of it.
_N_CHUNK = 384
_UNROLL = 8


def _kernel(
    ids_smem,
    x_ref,
    ids_ref,
    w_ref,
    up_hbm,
    down_hbm,
    out_ref,
    up_buf,
    down_buf,
    acc_ref,
    hit_ref,
    active_ref,
    sem,
    *,
    num_buffers,
):
    m, h = x_ref.shape
    experts = up_hbm.shape[0]
    picks = ids_smem.shape[0]
    nb = num_buffers

    def clear(e, carry):
        hit_ref[e] = 0
        return carry

    def mark(p, carry):
        hit_ref[ids_smem[p]] = 1
        return carry

    def compact(e, count):
        # Unconditional store: a later hit overwrites it, and no read touches
        # an entry >= count.
        active_ref[count] = e
        return count + hit_ref[e]

    lax.fori_loop(0, experts, clear, 0, unroll=_UNROLL)
    lax.fori_loop(0, picks, mark, 0, unroll=_UNROLL)
    count = lax.fori_loop(0, experts, compact, jnp.int32(0), unroll=_UNROLL)

    def copies(step):
        e, slot = active_ref[step], step % nb
        return (
            pltpu.make_async_copy(up_hbm.at[e], up_buf.at[slot], sem.at[slot, 0]),
            pltpu.make_async_copy(down_hbm.at[e], down_buf.at[slot], sem.at[slot, 1]),
        )

    for s in range(nb):

        @pl.when(s < count)
        def _prime(s=s):
            for c in copies(jnp.int32(s)):
                c.start()

    acc_ref[...] = jnp.zeros((m, h), jnp.float32)
    ids = ids_ref[...]
    weights = w_ref[...].astype(jnp.float32)

    def activation(step):
        e, slot = active_ref[step], step % nb
        # Each row's routing weight for e; 0 for rows that did not pick it.
        coef = jnp.sum(jnp.where(ids == e, weights, 0.0), axis=1, keepdims=True)
        up = jnp.dot(x_ref[...], up_buf[slot], preferred_element_type=jnp.float32)
        up = up.astype(jnp.bfloat16).astype(jnp.float32)
        act = jnp.square(jnp.maximum(up, 0.0)).astype(jnp.bfloat16)
        # The routing weight scales the activation, so the down product adds
        # straight into acc. Mask, not multiply: a row that did not pick e
        # adds exactly 0 even if its activation is not finite.
        act = jnp.where(coef != 0, act.astype(jnp.float32) * coef, 0.0)
        return act.astype(jnp.bfloat16)

    def down(step, act):
        slot = step % nb
        for n in range(0, h, _N_CHUNK):
            acc_ref[:, n : n + _N_CHUNK] += jnp.dot(
                act,
                down_buf[slot, :, n : n + _N_CHUNK],
                preferred_element_type=jnp.float32,
            )

        # The slot is free once both of this expert's products have read it.
        @pl.when(step + nb < count)
        def _refill():
            for c in copies(step + nb):
                c.start()

    def expert(step, act):
        # Software pipeline: the up product of expert step + 1 and the down
        # product of expert step are independent, so they run on the two MXUs
        # at once. Both waits come first (a DMA wait ends a scheduling block),
        # and the activation is carried in registers, not in VMEM, so no store
        # orders the two products.
        up_copy, _ = copies(step + 1)
        _, down_copy = copies(step)
        up_copy.wait()
        down_copy.wait()
        nxt = activation(step + 1)
        down(step, act)
        return nxt

    # count >= 1 because every id is in [0, E) and K >= 1; an out-of-range id
    # would leave the first wait without a copy.
    first_up, _ = copies(jnp.int32(0))
    first_up.wait()
    act = lax.fori_loop(0, count - 1, expert, activation(0))
    _, last_down = copies(count - 1)
    last_down.wait()
    down(count - 1, act)
    out_ref[...] = acc_ref[...].astype(out_ref.dtype)


def _tiled_bytes(rows, cols, itemsize, info):
    sublanes = info.num_sublanes * max(1, 4 // itemsize)
    rows = pl.cdiv(rows, sublanes) * sublanes
    cols = pl.cdiv(cols, info.num_lanes) * info.num_lanes
    return rows * cols * itemsize


def can_use_tp_decode_moe(x, up, down, topk_weights, topk_ids) -> bool:
    """Trace-time admission on shapes and dtypes."""
    info = pltpu.get_tpu_info()
    if x.ndim != 2 or up.ndim != 3 or down.ndim != 3:
        return False
    m, h = x.shape
    experts, _, w = up.shape
    return (
        m in ROW_BUCKETS
        and up.shape == (experts, h, w)
        and down.shape == (experts, w, h)
        and w % info.num_lanes == 0
        and h % _N_CHUNK == 0
        and topk_weights.shape == topk_ids.shape
        and topk_ids.shape[0] == m
        and x.dtype == up.dtype == down.dtype == jnp.bfloat16
        and topk_ids.dtype == jnp.int32
    )


@functools.partial(jax.jit, static_argnames=("num_buffers",))
def tp_decode_moe(x, up, down, topk_weights, topk_ids, *, num_buffers=NUM_BUFFERS):
    """This rank's partial of the routed experts, bf16 [T, H].

    Args:
      x: [T, H] bf16 hidden states.
      up: [E, H, W] bf16, this rank's W columns of every expert's up projection.
      down: [E, W, H] bf16, the matching rows of every down projection.
      topk_weights: [T, K] routing weights (rounded to bf16, as the GMM path).
      topk_ids: [T, K] int32 expert ids in [0, E).
      num_buffers: weight ring depth.

    Returns:
      sum over (t, k) of w[t, k] * relu(x[t] @ up[e])^2 @ down[e], e = ids[t, k].
    """
    if num_buffers < 2:
        raise ValueError(
            f"num_buffers must be >= 2 (two slots are read at once), got {num_buffers}"
        )
    m, h = x.shape
    experts, _, w = up.shape
    info = pltpu.get_tpu_info()
    slot = _tiled_bytes(h, w, 2, info) + _tiled_bytes(w, h, 2, info)
    need = (
        num_buffers * slot
        + 2 * _tiled_bytes(m, h, 2, info)  # x, out
        + _tiled_bytes(m, h, 4, info)  # acc
        + 2 * _tiled_bytes(m, topk_ids.shape[1], 4, info)
    )
    topk_weights = topk_weights.astype(jnp.bfloat16)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_kernel, num_buffers=num_buffers),
        out_shape=jax.ShapeDtypeStruct((m, h), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem, vmem, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((num_buffers, h, w), up.dtype),
                pltpu.VMEM((num_buffers, w, h), down.dtype),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((num_buffers, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=min(int(need * 1.25) + (4 << 20), info.vmem_capacity_bytes)
        ),
        name=f"tp_decode_moe-e_{experts}-m_{m}-h_{h}-w_{w}-nb_{num_buffers}",
    )(topk_ids.reshape(-1), x, topk_ids, topk_weights, up, down)

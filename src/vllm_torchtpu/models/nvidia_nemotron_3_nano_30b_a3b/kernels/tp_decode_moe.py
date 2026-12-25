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

Every rank holds a W-column slice of all E experts (up [E, H, Wu], down
[E, W, H]; Wu is W rounded up to whole lane tiles, the up columns past W zero)
and computes every routed pair on it; the caller's all-reduce sums the ranks'
partials. A down ring slot holds Wu rows: a copy fills the first W and the
rest are zeroed once at entry, so the down product adds exact zeros there.
A decode batch hits most experts with one to a few rows each, so the cost is
reading each hit expert's slice once: the kernel compacts the hit experts from
topk_ids (scalar prefetch) and streams their slices through a ring of VMEM
slots, copies issued ahead of compute, multiplying all T rows of x per expert
and keeping each row's own routing weight.

`tp_decode_moe_all_reduce` is the same kernel ending the MoE layer: it
computes the shared expert's partial from its weights while the first expert
copies are in flight (the MXUs are idle until they land), adds it to the
scaled routed partial and all-reduces the sum over the ranks itself
(kernels/experimental/moe_tp_decode/all_reduce.py), its barrier round issued
at entry so the expert weight stream hides it.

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
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

ROW_BUCKETS = (16, 32, 64)
# Weight ring depth: two slots are being read (one expert's up product, the
# previous one's down product), so num_buffers - 2 experts' copies run ahead.
# 5 and 6 measured no faster than 4 at T=16/32/64 with Nemotron-3-Nano shapes.
NUM_BUFFERS = 4
# Output columns per down-projection chunk; bounds the live f32 product
# ([64, 384] f32 at the largest row bucket). Hidden must be a multiple of it.
_N_CHUNK = 384
_UNROLL = 8


def _routed_experts(
    ids_smem,
    x_ref,
    ids_ref,
    w_ref,
    up_hbm,
    down_hbm,
    up_buf,
    down_buf,
    acc_ref,
    hit_ref,
    active_ref,
    sem,
    *,
    num_buffers,
    while_copies_start=None,
):
    """acc_ref = this rank's f32 partial of the routed experts.

    `while_copies_start`, if given, runs once the first copies are issued and
    before the first wait."""
    m, h = x_ref.shape
    experts, _, wu = up_hbm.shape
    w = down_hbm.shape[1]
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

    def down_slot(slot):
        return down_buf.at[slot] if w == wu else down_buf.at[slot, pl.ds(0, w)]

    def copies(step):
        e, slot = active_ref[step], step % nb
        return (
            pltpu.make_async_copy(up_hbm.at[e], up_buf.at[slot], sem.at[slot, 0]),
            pltpu.make_async_copy(down_hbm.at[e], down_slot(slot), sem.at[slot, 1]),
        )

    if w < wu:
        # No copy writes these rows; uninitialised VMEM times a zero activation
        # could be NaN.
        down_buf[:, w:, :] = jnp.zeros((nb, wu - w, h), down_buf.dtype)

    for s in range(nb):

        @pl.when(s < count)
        def _prime(s=s):
            for c in copies(jnp.int32(s)):
                c.start()

    if while_copies_start is not None:
        while_copies_start()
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


def _kernel(
    ids_smem, x_ref, ids_ref, w_ref, up_hbm, down_hbm, out_ref, *scratch, num_buffers
):
    _routed_experts(
        ids_smem,
        x_ref,
        ids_ref,
        w_ref,
        up_hbm,
        down_hbm,
        *scratch,
        num_buffers=num_buffers,
    )
    acc_ref = scratch[2]
    out_ref[...] = acc_ref[...].astype(out_ref.dtype)


def _kernel_all_reduce(
    ids_smem,
    rank_smem,
    x_ref,
    ids_ref,
    w_ref,
    shared_up_t_ref,
    shared_down_ref,
    up_hbm,
    down_hbm,
    out_ref,
    up_buf,
    down_buf,
    acc_ref,
    hit_ref,
    active_ref,
    sem,
    shared_ref,
    *ar_scratch,
    num_buffers,
    spec,
    scale,
):
    # The barrier round of the all-reduce runs beside the expert stream.
    all_reduce.prologue(spec)

    def compute_shared():
        shared_ref[...] = shared_expert(
            x_ref[...], shared_up_t_ref[...], shared_down_ref[...]
        )

    _routed_experts(
        ids_smem,
        x_ref,
        ids_ref,
        w_ref,
        up_hbm,
        down_hbm,
        up_buf,
        down_buf,
        acc_ref,
        hit_ref,
        active_ref,
        sem,
        num_buffers=num_buffers,
        while_copies_start=compute_shared,
    )
    m, h = x_ref.shape
    f32 = jnp.float32
    # bf16(shared + bf16(scale * bf16(routed))): the roundings of the MoE
    # runner's combine of the routed and shared outputs.
    routed = acc_ref[...].astype(jnp.bfloat16).astype(f32)
    scaled = (routed * scale).astype(jnp.bfloat16).astype(f32)
    partial = (shared_ref[...].astype(f32) + scaled).astype(jnp.bfloat16)
    if spec.h > h:
        pad = jnp.zeros((m, spec.h - h), jnp.bfloat16)
        partial = jnp.concatenate([partial, pad], axis=1)
    all_reduce.epilogue(spec, rank_smem[0], jnp.int32(m), partial, out_ref, ar_scratch)


def shared_expert(x, up_t, down):
    """bf16(relu(bf16(x @ up_t.T))^2 @ down), rounded as vLLM's NemotronH MLP
    rounds it in bf16 (relu is exact and the square rounds once, so squaring
    in f32 gives the same bits).

    x [T, H], up_t [S, H], down [S, H], bf16; S is this rank's share of the
    shared expert's intermediate dim. The up projection is taken transposed
    because that is how its [H, S] weight is laid out (minor dim H): read as
    [S, H] it needs no relayout copy."""
    f32 = jnp.float32
    nt = (((1,), (1,)), ((), ()))
    # reduce_precision, not a bf16 round trip, which XLA may drop as excess
    # precision on the buckets that run this outside the kernel.
    u = _round_to_bf16(lax.dot_general(x, up_t, nt, preferred_element_type=f32))
    a = _round_to_bf16(jnp.square(jnp.maximum(u, 0.0))).astype(jnp.bfloat16)
    y = _round_to_bf16(jnp.dot(a, down, preferred_element_type=f32))
    return y.astype(jnp.bfloat16)


def _round_to_bf16(v):
    return lax.reduce_precision(v, exponent_bits=8, mantissa_bits=7)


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
    experts, _, wu = up.shape
    w = down.shape[1]
    return (
        m in ROW_BUCKETS
        and up.shape == (experts, h, wu)
        and down.shape == (experts, w, h)
        and wu % info.num_lanes == 0
        and w % info.get_sublane_tiling(jnp.bfloat16) == 0
        and wu - info.num_lanes < w <= wu
        and h % _N_CHUNK == 0
        and topk_weights.shape == topk_ids.shape
        and topk_ids.shape[0] == m
        and x.dtype == up.dtype == down.dtype == jnp.bfloat16
        and topk_ids.dtype == jnp.int32
    )


def can_use_tp_decode_moe_all_reduce(
    x,
    up,
    down,
    topk_weights,
    topk_ids,
    shared_up_t,
    shared_down,
    *,
    n_ranks,
    width,
    scale,
) -> bool:
    """Trace-time admission of `tp_decode_moe_all_reduce`."""
    info = pltpu.get_tpu_info()
    return (
        can_use_tp_decode_moe(x, up, down, topk_weights, topk_ids)
        and shared_up_t.ndim == 2
        and shared_up_t.shape[1] == x.shape[1]
        and shared_down.shape == shared_up_t.shape
        and shared_up_t.dtype == shared_down.dtype == x.dtype
        and width >= x.shape[1]
        and all_reduce.supported(n_ranks, x.shape[0], width, info)
        and _exact_in_bf16(scale)
        # The shared expert's weights are whole VMEM operands.
        and _all_reduce_call(
            x, up, topk_ids, shared_up_t, n_ranks, width, NUM_BUFFERS, info
        )[2]
        <= info.vmem_capacity_bytes
    )


def _exact_in_bf16(value: float) -> bool:
    # numpy, not jnp: this runs at trace time, where jnp would give a tracer.
    return float(np.asarray(value, dtype=jnp.bfloat16)) == float(value)


def _experts_call(m, h, wu, experts, k, num_buffers, info):
    """(scratch shapes, VMEM bytes) of the routed-expert part of a call."""
    if num_buffers < 2:
        raise ValueError(
            f"num_buffers must be >= 2 (two slots are read at once), got {num_buffers}"
        )
    slot = _tiled_bytes(h, wu, 2, info) + _tiled_bytes(wu, h, 2, info)
    need = (
        num_buffers * slot
        + _tiled_bytes(m, h, 2, info)  # x
        + _tiled_bytes(m, h, 4, info)  # acc
        + 2 * _tiled_bytes(m, k, 4, info)
    )
    scratch = [
        pltpu.VMEM((num_buffers, h, wu), jnp.bfloat16),
        pltpu.VMEM((num_buffers, wu, h), jnp.bfloat16),
        pltpu.VMEM((m, h), jnp.float32),
        pltpu.SMEM((experts,), jnp.int32),
        pltpu.SMEM((experts,), jnp.int32),
        pltpu.SemaphoreType.DMA((num_buffers, 2)),
    ]
    return scratch, need


def _all_reduce_call(x, up, topk_ids, shared_up_t, n_ranks, width, num_buffers, info):
    """(all-reduce spec, scratch shapes, VMEM bytes) of a
    `tp_decode_moe_all_reduce` call."""
    m, h = x.shape
    experts, _, wu = up.shape
    spec = all_reduce.make_spec(n_ranks, m, width)
    scratch, need = _experts_call(
        m, h, wu, experts, topk_ids.shape[1], num_buffers, info
    )
    s = shared_up_t.shape[0]
    need += (
        2 * _tiled_bytes(s, h, 2, info)  # shared_up_t, shared_down
        + _tiled_bytes(m, h, 2, info)  # shared partial
        + _tiled_bytes(m, width, 2, info)  # out
        + all_reduce.vmem_bytes(spec, info)
    )
    scratch = [
        *scratch,
        pltpu.VMEM((m, h), jnp.bfloat16),
        *all_reduce.scratch_shapes(spec),
    ]
    return spec, scratch, need


def _vmem_limit(need, info):
    return min(int(need * 1.25) + (4 << 20), info.vmem_capacity_bytes)


@functools.partial(jax.jit, static_argnames=("num_buffers",))
def tp_decode_moe(x, up, down, topk_weights, topk_ids, *, num_buffers=NUM_BUFFERS):
    """This rank's partial of the routed experts, bf16 [T, H].

    Args:
      x: [T, H] bf16 hidden states.
      up: [E, H, Wu] bf16, this rank's W columns of every expert's up
        projection, zero-padded to Wu (whole lane tiles).
      down: [E, W, H] bf16, the matching rows of every down projection.
      topk_weights: [T, K] routing weights (rounded to bf16, as the GMM path).
      topk_ids: [T, K] int32 expert ids in [0, E).
      num_buffers: weight ring depth.

    Returns:
      sum over (t, k) of w[t, k] * relu(x[t] @ up[e])^2 @ down[e], e = ids[t, k].
    """
    m, h = x.shape
    experts, _, wu = up.shape
    w = down.shape[1]
    info = pltpu.get_tpu_info()
    scratch, need = _experts_call(
        m, h, wu, experts, topk_ids.shape[1], num_buffers, info
    )
    need += _tiled_bytes(m, h, 2, info)  # out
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
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit(need, info)),
        name=f"tp_decode_moe-e_{experts}-m_{m}-h_{h}-w_{w}-wu_{wu}-nb_{num_buffers}",
    )(topk_ids.reshape(-1), x, topk_ids, topk_weights, up, down)


@functools.partial(
    jax.jit, static_argnames=("n_ranks", "width", "scale", "num_buffers")
)
def tp_decode_moe_all_reduce(
    x,
    up,
    down,
    topk_weights,
    topk_ids,
    shared_up_t,
    shared_down,
    rank,
    *,
    n_ranks,
    width,
    scale,
    num_buffers=NUM_BUFFERS,
):
    """The MoE layer's output at decode, all-reduced in the kernel, bf16 [T, width].

    Per rank, bf16(shared + bf16(scale * bf16(routed))), routed this rank's
    `tp_decode_moe` partial and shared `shared_expert(x, shared_up_t,
    shared_down)` (this rank's [S, H] slices of the shared expert),
    is zero-padded to `width` and summed over the ranks by
    `all_reduce.epilogue`; the barrier round (`all_reduce.prologue`) runs at
    entry, beside the expert weight stream. Call under shard_map over the 1-D
    mesh of `n_ranks` ranks; `rank` ([1, 1] int32) is this device's mesh
    index, and columns >= H of the result are zero.
    """
    m, h = x.shape
    experts, _, wu = up.shape
    w = down.shape[1]
    s = shared_up_t.shape[0]
    info = pltpu.get_tpu_info()
    spec, scratch, need = _all_reduce_call(
        x, up, topk_ids, shared_up_t, n_ranks, width, num_buffers, info
    )
    topk_weights = topk_weights.astype(jnp.bfloat16)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(
            _kernel_all_reduce, num_buffers=num_buffers, spec=spec, scale=float(scale)
        ),
        out_shape=jax.ShapeDtypeStruct((m, width), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vmem, vmem, vmem, vmem, vmem, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_vmem_limit(need, info),
            collective_id=all_reduce.COLLECTIVE_ID,
        ),
        name=(
            f"tp_decode_moe_all_reduce-e_{experts}-m_{m}-h_{h}-w_{w}-wu_{wu}"
            f"-s_{s}-nb_{num_buffers}-n_{n_ranks}"
        ),
    )(
        topk_ids.reshape(-1),
        rank.reshape(-1).astype(jnp.int32),
        x,
        topk_ids,
        topk_weights,
        shared_up_t,
        shared_down,
        up,
        down,
    )

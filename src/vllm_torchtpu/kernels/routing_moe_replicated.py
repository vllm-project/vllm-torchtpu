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
"""Routing MoE for replicated tokens, its dispatch metadata in one kernel.

tokamax's routing MoE derives routing_gmm's row order with a stable XLA sort
of the flattened top-k ids and a one-hot sum for the group sizes, and the
output reduction packs its per-token weight records with a dozen more XLA ops.
At decode sizes (hundreds of picks) each of those ops costs more in fixed
overhead than in work. `dispatch_metadata` computes the same arrays in one
kernel, as a counting sort: a pick's position is its expert's start (the
exclusive prefix of the group sizes) plus the picks of that expert before it
in flattened order, and the row -> pick map is a select-sum over the picks.
`_output_reduce` then sums each of the rank's tokens' rows with tokamax's own
per-token reduction, without the 16-token padding of tokamax's kernel.

With expert slices (layers/adapter/routing_moe.py, "Expert slices") every
pick of an expert is routed to each of its S slices. The sorted order of the
slices restricted to one device is the sorted order of the whole experts of
its group, so the kernel sorts the whole picks, and each device runs
routing_gmm on the whole group sizes from its group's first expert: its rows
are its group's whole rows, each scattered to the slot of its own slice.
"""

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.combine import (
    config as tk_combine_config,
)
from tokamax._src.ops.experimental.routing_moe.combine import kernel as tk_combine
from tokamax._src.ops.experimental.routing_moe.combine import plan as tk_combine_plan
from tokamax._src.ops.experimental.routing_moe.combine import spec as tk_combine_spec
from tokamax._src.ops.experimental.routing_moe.common import arg as tk_arg
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info,
    layout_util,
)
from tokamax._src.ops.experimental.routing_moe.common import (
    out_format as tk_out_format,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import kernel as tk_gmm
from tokamax._src.ops.experimental.routing_moe.gmm import memory_ref as tk_memory_ref
from tokamax._src.ops.experimental.routing_moe.gmm import metadata as tk_metadata
from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
from tokamax._src.ops.experimental.routing_moe.layer import spec as tk_moe_spec
from tokamax._src.ops.experimental.routing_moe.pack import config as tk_pack_config
from tokamax._src.ops.experimental.routing_moe.pack import kernel as tk_pack
from tokamax._src.ops.experimental.routing_moe.pack import plan as tk_pack_plan
from tokamax._src.ops.experimental.routing_moe.pack import spec as tk_pack_spec

from vllm_torchtpu.kernels import routing_gmm_known_rows, shared_expert_stream
from vllm_torchtpu.kernels.collectives import staged_tp32

LANES = 128
# MXU operands above 256 are split in base-256 digits to stay exact in bf16.
_DIGIT = 256


# Lane tiles of experts `_exclusive_prefix` stacks on one vreg's sublanes.
_MAX_EXPERT_TILES = 8
# Bounds the kernel's [tokens, tokens] and [tokens, experts] temporaries.
_MAX_TOKENS = 256


# Bounds the lane rows of the output reduction's weight records under slices.
_MAX_RECORD_ROWS = 8

# `router_topk.NEG` rounded to bf16, so that its low 16 bits are zero.
_NEG = float(np.asarray(-3.0e38, jnp.bfloat16))
_HIGH16 = -(1 << 16)  # 0xFFFF0000 as int32
_TINY = float(jnp.finfo(jnp.bfloat16).tiny)


def supported(
    num_tokens: int, topk: int, num_experts: int, ep_size: int, split: int = 1
) -> bool:
    """Shapes `dispatch_metadata` and `routing_moe` handle, for whole experts
    (`num_experts`, `topk` picks per token) served in `split` slices.

    Picks fill whole lane tiles, and there are at least as many picks as
    experts: below that routing_gmm walks only the experts with rows and
    reads the sorted rows' experts, which this kernel does not produce. The
    experts (and the skip id) fit `_MAX_EXPERT_TILES` lane tiles, and each
    rank's weight records fit one lane row (`_MAX_RECORD_ROWS` with slices,
    whose records list every slice's pick).
    """
    # Plain // and %: the MoE runner asks this under torch.compile, which
    # cannot trace divmod (or pl.cdiv).
    record_rows = 1 if split == 1 else _MAX_RECORD_ROWS
    picks = num_tokens * topk
    tokens_per_rank = num_tokens // ep_size
    return (
        num_tokens % ep_size == 0
        and ep_size % split == 0
        and picks % LANES == 0
        and num_experts <= picks <= 2560
        and num_tokens <= _MAX_TOKENS
        and (num_experts + LANES) // LANES <= _MAX_EXPERT_TILES
        and tokens_per_rank * (topk * split + 2) <= record_rows * LANES
    )


def _f32_floordiv(x: jax.Array, d: int) -> jax.Array:
    """floor(x / d) for small non-negative ints held as f32 (exact)."""
    return jnp.floor((x + 0.5) * (1.0 / d))


def _bf16_bits(u: jax.Array) -> jax.Array:
    """bf16 bit pattern (round to nearest even) of finite f32 bits u, as i32."""
    lsb = jax.lax.shift_right_logical(u, 16) & 1
    return jax.lax.shift_right_logical(u + 0x7FFF + lsb, 16) & 0xFFFF


def _exclusive_prefix(sizes: jax.Array) -> jax.Array:
    """Exclusive prefix sum of a [1, n * 128] row of counts below 2^16."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    tiles = sizes.shape[1] // LANES
    # Lane tile r of the counts on sublane r (low digit) and 8 + r (high).
    sub = jax.lax.broadcasted_iota(jnp.int32, (16, LANES), 0)
    hi = _f32_floordiv(sizes, _DIGIT)
    lo = sizes - _DIGIT * hi
    stacked = jnp.zeros((16, LANES), f32)
    for r in range(tiles):
        lanes = slice(r * LANES, (r + 1) * LANES)
        stacked = jnp.where(sub == r, lo[:, lanes], stacked)
        stacked = jnp.where(sub == 8 + r, hi[:, lanes], stacked)
    row = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1)
    within = jnp.dot(
        stacked.astype(bf16), (row < col).astype(bf16), preferred_element_type=f32
    )
    within = within[0:8] + _DIGIT * within[8:16]  # [8, 128] in-tile prefix
    out, carry = [], jnp.zeros((1, 1), f32)
    for r in range(tiles):
        out.append(within[r : r + 1] + carry)
        lanes = slice(r * LANES, (r + 1) * LANES)
        carry = carry + jnp.sum(sizes[:, lanes], axis=1, keepdims=True)
    return jnp.concatenate(out, axis=1)


def _kernel(shard_ref, ids_ref, w_ref, *out_refs, **params):
    """`_dispatch` of picks given as top-k ids and weights."""
    _dispatch(
        shard_ref, ids_ref[...], w_ref[...].astype(jnp.float32), *out_refs, **params
    )


def _dispatch(
    shard_ref,
    ids,
    w,
    group_sizes_ref,
    scatter_ref,
    gather_ref,
    records_ref,
    *,
    num_experts: int,
    tokens_per_rank: int,
    split: int,
):
    """The dispatch arrays (`dispatch_metadata`) of picks `ids` [T, K] with
    f32 weights `w` [T, K]."""
    num_tokens, topk = ids.shape
    picks = num_tokens * topk
    expert_lanes = pl.cdiv(num_experts + 1, LANES) * LANES
    f32, bf16 = jnp.float32, jnp.bfloat16

    # A zero weight (+-0.0 bits: a compare would also flush a subnormal)
    # routes the pick to the skip id `num_experts`. `_received_rows` counts
    # the rows a rank receives from the same bits in the records.
    w_bits = pltpu.bitcast(w, jnp.int32)
    key = jnp.where((w_bits & 0x7FFFFFFF) == 0, num_experts, ids)

    # onehot(k)[t, e] = (token t's k-th pick is expert e).
    expert = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, expert_lanes), 1)

    def onehot(k):
        return (key[:, k : k + 1] == expert).astype(f32)

    per_token = functools.reduce(jnp.add, [onehot(k) for k in range(topk)])
    sizes = jnp.sum(per_token, axis=0, keepdims=True)  # [1, E]
    starts = _exclusive_prefix(sizes)

    # Picks of each expert in earlier tokens: a strictly lower-triangular
    # matmul over tokens (per_token counts stay below 256: top-k <= 255).
    row_t = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 0)
    col_t = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, num_tokens), 1)
    earlier_tokens = jnp.dot(
        (col_t < row_t).astype(bf16),
        per_token.astype(bf16),
        preferred_element_type=f32,
    )
    # cur[t, e]: position of token t's next pick of expert e. Within a token
    # picks follow top-k order, which is the flattened order.
    cur = earlier_tokens + starts
    pos = []
    for k in range(topk):
        hot = onehot(k)
        pos.append(jnp.sum(hot * cur, axis=1, keepdims=True))  # [T, 1]
        cur = cur + hot

    # Row -> pick: row p takes the flattened index of the pick at position p,
    # scattered to the slot of this device's slice of the pick's expert.
    token = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, LANES), 0).astype(f32)
    lane = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, LANES), 1).astype(f32)
    for r in range(picks // LANES):
        row = jnp.zeros((num_tokens, LANES), f32)
        for k in range(topk):
            row = row + jnp.where(pos[k] == lane + r * LANES, token * topk + k, 0)
        flat = jnp.sum(row, axis=0, keepdims=True)
        if split > 1:
            flat_slot = flat * split + (shard_ref[0] % split).astype(f32)
        else:
            flat_slot = flat
        scatter_ref[r : r + 1, :] = flat_slot.astype(jnp.int32)
        gather_ref[r : r + 1, :] = _f32_floordiv(flat, topk).astype(jnp.int32)
    # Rows past the picks, which routing_gmm never reaches: the arrays have
    # the length of the slices' picks, which sizes routing_gmm's output.
    for r in range(picks // LANES, scatter_ref.shape[0]):
        scatter_ref[r : r + 1, :] = jnp.zeros((1, LANES), jnp.int32)
        gather_ref[r : r + 1, :] = jnp.zeros((1, LANES), jnp.int32)
    for r in range(group_sizes_ref.shape[0]):
        lanes = slice(r * LANES, (r + 1) * LANES)
        group_sizes_ref[r : r + 1, :] = sizes[:, lanes].astype(jnp.int32)

    # Output reduction records of this rank's tokens: [k_lo, span, w[topk]]
    # per token over the slices' picks (each weight once per slice), each
    # weight's bf16 bits in both halves of a word (tokamax combine kernel's
    # TokenWeights), zeros after them. `_received_rows` reads this layout.
    record = topk * split + 2
    # The rank's rows, picked by masked sums of their bits (exact: one term
    # each, and a -0.0 weight keeps its sign bit): a dynamic row slice need
    # not be tile-aligned.
    w_token = jax.lax.broadcasted_iota(jnp.int32, w.shape, 0)
    first = shard_ref[0] * tokens_per_rank
    own = jnp.concatenate(
        [
            jnp.sum(jnp.where(w_token == first + t, w_bits, 0), axis=0, keepdims=True)
            for t in range(tokens_per_rank)
        ],
        axis=0,
    )
    k_iota = jax.lax.broadcasted_iota(jnp.int32, own.shape, 1)
    valid = (own & 0x7FFFFFFF) != 0
    k_lo = jnp.min(jnp.where(valid, k_iota, topk), axis=1, keepdims=True)
    k_hi = jnp.max(jnp.where(valid, k_iota, -1), axis=1, keepdims=True)
    span = jnp.maximum(k_hi - k_lo + 1, 0)
    k_lo = jnp.where(span > 0, k_lo, 0)
    if split > 1:
        k_lo, span = k_lo * split, span * split
    bits = _bf16_bits(own)
    packed = jax.lax.shift_left(bits, 16) | bits
    word = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    words = [jnp.zeros((1, LANES), jnp.int32) for _ in range(records_ref.shape[0])]

    def put(i, value):
        r, lane_i = divmod(i, LANES)
        words[r] = jnp.where(word == lane_i, value, words[r])

    for t in range(tokens_per_rank):
        base = t * record
        put(base, k_lo[t : t + 1])
        put(base + 1, span[t : t + 1])
        for k in range(topk):
            for h in range(split):
                put(base + 2 + k * split + h, packed[t : t + 1, k : k + 1])
    if len(words) == 1:
        records_ref[...] = words[0]
    else:
        for r, row_words in enumerate(words):
            records_ref[r : r + 1, :] = row_words


def _route(logits, padding, topk: int, weights_dtype):
    """Router picks of bf16 `logits` [T, N]: the top `topk` experts of
    softmax(logits) by repeated max-and-mask (ties to the lowest id), their
    probabilities renormalized to sum to 1, rounded to `weights_dtype`, and
    zeroed where `padding` [T, 1] is nonzero. Returns (ids int32, weights f32),
    [T, topk], weights descending.

    The picks are those of softmax in float32, `router_topk.select`, then
    renormalization (moe_routing.select_experts), since exp is monotonic,
    except among experts whose f32 probabilities tie while their logits do
    not (logits closer than an f32 ulp of their distance to the row's max):
    there the larger logit wins here and the lower id there, at equal
    probability and weight. Each pass reduces one f32 key per
    expert: the logit with its low 16 mantissa bits, which are zero in a bf16
    value, set to an expert rank that orders ties by id, so that one max
    yields the value and the lowest tied id at once. The weights are
    exp(l_k - l_0) / sum_j exp(l_j - l_0), the renormalized softmax without
    its full denominator, which cancels: they may differ from the unfused
    ops' in the last float32 bits. A row holding a NaN routes like an all-NaN
    row there: ids 0..topk-1, NaN weights.
    """
    rows, n = logits.shape
    f32, i32 = jnp.float32, jnp.int32
    x = logits.astype(f32)
    nan_row = jnp.max(jnp.where(x != x, 1.0, 0.0), axis=1, keepdims=True) > 0
    # Clamp as `router_topk._select_kernel` does (to a bf16 value). A zero
    # logit becomes the least normal bf16, the next value up: its key must
    # be a normal float, and exp cannot tell them apart.
    x = jnp.where((x > _NEG) & jnp.logical_not(nan_row), x, _NEG)
    x = jnp.where(x == 0, _TINY, x)
    bits = jax.lax.bitcast_convert_type(x, i32)
    expert = jax.lax.broadcasted_iota(i32, (rows, n), 1)
    # A larger low part makes a positive key larger, a negative one smaller.
    rank = jnp.where(bits < 0, expert, (n - 1) - expert)
    key = jax.lax.bitcast_convert_type(bits | rank, f32)
    lane = jax.lax.broadcasted_iota(i32, (rows, topk), 1)
    ids = jnp.zeros((rows, topk), i32)
    w = jnp.zeros((rows, topk), f32)
    top = None
    for j in range(topk):
        m = jnp.max(key, axis=1, keepdims=True)
        m_bits = jax.lax.bitcast_convert_type(m, i32)
        value = jax.lax.bitcast_convert_type(m_bits & _HIGH16, f32)
        top = value if top is None else top
        low = m_bits & 0xFFFF
        ids = jnp.where(lane == j, jnp.where(m_bits < 0, low, (n - 1) - low), ids)
        w = jnp.where(lane == j, jnp.exp(value - top), w)
        key = jnp.where(key == m, -jnp.inf, key)
    w = w / jnp.sum(w, axis=1, keepdims=True)
    # No logit above the clamp: keep the row poisonous, as the unfused ops do.
    w = jnp.where(top <= _NEG, jnp.nan, w)
    w = w.astype(weights_dtype).astype(f32)
    return ids, jnp.where(padding != 0, 0.0, w)


def _routed_kernel(
    shard_ref, logits_ref, padding_ref, *out_refs, topk, weights_dtype, **params
):
    """`_dispatch` of the router picks (`_route`) of `logits_ref`."""
    rows = logits_ref.shape[0]
    # padding [1, T] onto the tokens' sublanes: a masked sum, exact.
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, rows), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (rows, rows), 1)
    padding = jnp.sum(jnp.where(row == col, padding_ref[...], 0), axis=1, keepdims=True)
    ids, w = _route(logits_ref[...], padding, topk, weights_dtype)
    _dispatch(shard_ref, ids, w, *out_refs, **params)


def _hbm_outputs_kernel(body, shard_ref, a_ref, b_ref, *refs):
    """Runs `body` on VMEM copies of the outputs, then copies them out."""
    outputs, vmem, sems = refs[:4], refs[4:8], refs[8]
    body(shard_ref, a_ref, b_ref, *vmem)
    copies = [
        pltpu.make_async_copy(v, o, sems.at[i])
        for i, (v, o) in enumerate(zip(vmem, outputs, strict=True))
    ]
    for c in copies:
        c.start()
    for c in copies:
        c.wait()


def _counting_kernel(body, shard_ref, a_ref, b_ref, row_ref, counts_in, *refs):
    """`_hbm_outputs_kernel` whose last output is `counts_in` (aliased: the
    same buffer) with one added in its rows from row_ref[0] on, one lane per
    expert, for every expert with a pick."""
    del counts_in  # The same buffer as the last output.
    outputs, counts_out = refs[:4], refs[4]
    vmem, counts, sems = refs[5:9], refs[9], refs[10]
    mine = counts_out.at[pl.ds(row_ref[0], counts.shape[0])]
    fetch = pltpu.make_async_copy(mine, counts, sems.at[4])
    fetch.start()
    body(shard_ref, a_ref, b_ref, *vmem)
    fetch.wait()
    # vmem[0]: the group sizes, [rows, LANES] over the experts.
    counts[...] += (vmem[0][...] > 0).astype(jnp.int32)
    out = [
        pltpu.make_async_copy(v, o, sems.at[i])
        for i, (v, o) in enumerate(zip(vmem, outputs, strict=True))
    ]
    out.append(pltpu.make_async_copy(counts, mine, sems.at[4]))
    for c in out:
        c.start()
    for c in out:
        c.wait()


def _check_counts(counts: jax.Array, num_experts: int) -> None:
    if (
        num_experts % LANES
        or counts.ndim != 2
        or counts.shape[1] != LANES
        or counts.shape[0] < num_experts // LANES
        or counts.dtype != jnp.int32
    ):
        raise ValueError(
            f"counts {counts.dtype}{counts.shape} need {num_experts} experts "
            "in whole int32 lane rows"
        )


def _counts_row(counts_row: jax.Array | None) -> jax.Array:
    """The first counts row a call adds to, as a [1] int32 operand."""
    if counts_row is None:
        return jnp.zeros((1,), jnp.int32)
    return jnp.reshape(counts_row, (1,)).astype(jnp.int32)


def _dispatch_call(
    body,
    shard: jax.Array,
    a: jax.Array,
    b: jax.Array,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    tokens_per_rank: int,
    split: int,
    interpret: bool,
    counts: jax.Array | None = None,
    counts_row: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """The dispatch kernel with `body`(shard_ref, a_ref, b_ref, outputs...)
    and its outputs reshaped as `dispatch_metadata` returns them, then with
    `counts` the counts updated (`dispatch_metadata`)."""
    ep_size = num_tokens // tokens_per_rank
    if not supported(num_tokens, topk, num_experts, ep_size, split):
        raise ValueError(
            f"unsupported dispatch shape {(num_tokens, topk)} at {tokens_per_rank} "
            f"tokens per rank, {num_experts} experts in {split} slice(s)"
        )
    rows = num_tokens * topk * split // LANES
    record_rows = pl.cdiv(tokens_per_rank * (topk * split + 2), LANES)
    out_shape = (
        jax.ShapeDtypeStruct((pl.cdiv(num_experts, LANES), LANES), jnp.int32),
        jax.ShapeDtypeStruct((rows, LANES), jnp.int32),
        jax.ShapeDtypeStruct((rows, LANES), jnp.int32),
        jax.ShapeDtypeStruct((record_rows, LANES), jnp.int32),
    )
    body = functools.partial(
        body,
        num_experts=num_experts,
        tokens_per_rank=tokens_per_rank,
        split=split,
    )
    # Inputs whole in VMEM; outputs written to HBM by the kernel, where
    # routing_gmm and the output reduction read them.
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ]
    scratch = [pltpu.VMEM(o.shape, o.dtype) for o in out_shape]
    operands = [shard.astype(jnp.int32), a, b]
    if counts is None:
        kernel = functools.partial(_hbm_outputs_kernel, body)
        scratch.append(pltpu.SemaphoreType.DMA((len(out_shape),)))
    else:
        _check_counts(counts, num_experts)
        kernel = functools.partial(_counting_kernel, body)
        in_specs += [
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pl.ANY),
        ]
        operands += [_counts_row(counts_row), counts]
        out_shape = (*out_shape, jax.ShapeDtypeStruct(counts.shape, jnp.int32))
        scratch += [
            pltpu.VMEM(out_shape[0].shape, jnp.int32),
            pltpu.SemaphoreType.DMA((5,)),
        ]
    outs = pl.pallas_call(
        kernel,
        out_shape=tuple(pltpu.HBM(o.shape, o.dtype) for o in out_shape),
        in_specs=in_specs,
        out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(out_shape),
        scratch_shapes=scratch,
        # The counts in place: no copy of them when the caller donates them,
        # or when they come from the previous layer's call (`dispatch_metadata`).
        input_output_aliases={} if counts is None else {4: 4},
        name="routing_moe_dispatch",
        interpret=interpret,
    )(*operands)
    sizes, scatter, gather, records = outs[:4]
    arrays = (
        sizes.reshape(-1)[:num_experts],
        scatter.reshape(-1),
        gather.reshape(-1),
        records.reshape(-1),
    )
    return arrays if counts is None else (*arrays, outs[4])


@functools.partial(
    jax.jit,
    static_argnames=("num_experts", "tokens_per_rank", "split", "interpret"),
)
def dispatch_metadata(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    shard: jax.Array,
    *,
    num_experts: int,
    tokens_per_rank: int,
    split: int = 1,
    interpret: bool = False,
    counts: jax.Array | None = None,
    counts_row: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """The arrays tokamax's routing MoE builds before and after routing_gmm.

    topk_ids [T, K] int32 global expert ids, topk_weights [T, K], shard [1]
    this rank's EP index. Returns `(group_sizes [E], scatter [T*K*S],
    gather [T*K*S], records [128 * n])`, S = `split`:

    - group_sizes: picks per expert, picks of zero weight left out;
    - scatter: flattened pick index of each row of the stable sort by
      expert id, picks of zero weight sorted last as expert `num_experts`;
      with S > 1 the slot of this rank's slice of that pick (the pick's
      index * S + shard % S), as if every pick were S picks, one per slice;
    - gather = the row's token;
    - records: the weight records of this rank's `tokens_per_rank` tokens,
      `[k_lo, span, w[K*S]]` each over the slices' picks, as tokamax's
      output reduction reads them (`TokenWeights`), zero-padded to whole
      lane rows.

    scatter and gather hold T*K rows, then zeros.

    With `counts` int32 [R, 128] (E a multiple of 128), also returns counts
    with one added in its E / 128 rows from `counts_row` (int32 [1], default
    0) on, one lane per expert, for each expert with a pick (routing_moe_eplb
    counts the experts a call streams). The kernel updates them in place:
    every layer can thread one buffer through its calls, with no copy
    between them.

    ``interpret`` runs the kernel on the host, for tests without a TPU.
    """
    num_tokens, topk = topk_ids.shape
    return _dispatch_call(
        _kernel,
        shard,
        topk_ids.astype(jnp.int32),
        topk_weights,
        num_tokens=num_tokens,
        topk=topk,
        num_experts=num_experts,
        tokens_per_rank=tokens_per_rank,
        split=split,
        interpret=interpret,
        counts=counts,
        counts_row=counts_row,
    )


def routed_supported(logits_dtype, num_experts: int) -> bool:
    """Whether `routed_dispatch_metadata` takes router logits of this dtype
    over `num_experts` experts (besides `supported`): `_route`'s keys hold a
    bf16 value and an expert id."""
    return jnp.dtype(logits_dtype) == jnp.bfloat16 and num_experts <= 1 << 16


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "tokens_per_rank",
        "split",
        "weights_dtype",
        "interpret",
    ),
)
def routed_dispatch_metadata(
    router_logits: jax.Array,
    padding: jax.Array,
    shard: jax.Array,
    *,
    topk: int,
    tokens_per_rank: int,
    split: int = 1,
    weights_dtype=jnp.bfloat16,
    interpret: bool = False,
    counts: jax.Array | None = None,
    counts_row: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """`dispatch_metadata` of the router's picks, routed in the same kernel.

    router_logits [T, E] bf16 over the E whole experts, padding [T] (nonzero:
    a padded token, whose weights are zeroed). The picks are
    moe_routing.select_experts' for a softmax router that renormalizes its
    top `topk` weights and rounds them to `weights_dtype` (`_route`).
    """
    num_tokens, num_experts = router_logits.shape
    if not routed_supported(router_logits.dtype, num_experts):
        raise ValueError(
            f"unsupported router logits {router_logits.dtype}[{num_experts}]"
        )
    return _dispatch_call(
        functools.partial(
            _routed_kernel, topk=topk, weights_dtype=jnp.dtype(weights_dtype)
        ),
        shard,
        router_logits,
        padding.astype(jnp.int32).reshape(1, num_tokens),
        num_tokens=num_tokens,
        topk=topk,
        num_experts=num_experts,
        tokens_per_rank=tokens_per_rank,
        split=split,
        interpret=interpret,
        counts=counts,
        counts_row=counts_row,
    )


def _output_reduce_config(
    rows_spec, num_tokens: int, topk: int, plan
) -> tk_combine_config.Config:
    """The config tokamax's output_reduce_unpack resolves for rows of
    `rows_spec`."""
    spec = tk_combine_spec.OutputReduceSpec(
        rows=rows_spec,
        num_tokens=num_tokens,
        topk=topk,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    resolved = tk_combine_plan.ResolvedOutputReducePlan.create(
        plan, spec=spec, tpu_info=tpu_info
    )
    return tk_combine_config.Config.create(spec=spec, plan=resolved, tpu_info=tpu_info)


def _output_reduce_kernel(
    records_hbm, rows_hbm, out_ref, rows_vmem, acc_vmem, weights_smem, sems, *, cfg
):
    """tokamax's output reduction (combine kernel's `_kernel`) for one batch
    of `out_ref`'s tokens: one DMA of their rows, tokamax's per-token sum
    (`_reduce_token`) and relayout, and only those tokens' rows out.

    tokamax's kernel pads the tokens to a 16-token batch and sums every pick
    of all 16; at a few tokens per rank most of its time is padding.
    """
    num_tokens, topk = out_ref.shape[0], cfg.spec.topk
    rows = rows_hbm.reshape(-1, topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes)
    weights = pltpu.make_async_copy(records_hbm, weights_smem, sems.at[0])
    own_rows = pltpu.make_async_copy(
        rows.at[pl.ds(0, num_tokens)], rows_vmem.at[pl.ds(0, num_tokens)], sems.at[1]
    )
    weights.start()
    own_rows.start()
    weights.wait()
    own_rows.wait()
    acc_u32 = acc_vmem.bitcast(jnp.uint32).reshape(
        cfg.plan.tokens_per_batch, -1, cfg.lanes
    )
    for t in range(num_tokens):
        token_weights = tk_combine.TokenWeights(weights_smem, t * (topk + 2))
        acc = tk_combine._reduce_token(rows_vmem, token_weights, t, cfg=cfg)
        acc = pltpu.bitcast(acc, jnp.uint32)
        acc_u32[t, : acc.shape[0]] = acc
    out = layout_util.load_compact_to_large(acc_vmem, cfg.spec.hidden_size)
    out_ref[...] = out[:num_tokens].astype(out_ref.dtype)


def _output_reduce_vmem_bytes(cfg) -> int:
    """VMEM bytes of `_output_reduce_kernel`'s scratch (`_output_reduce_operands`)."""
    batch, spec = cfg.plan.tokens_per_batch, cfg.spec
    rows = batch * spec.topk * spec.chunks * cfg.in_packing * cfg.lanes
    acc = batch * cfg.stride * cfg.acc_packing * cfg.lanes
    return (
        rows * jnp.dtype(spec.in_dtype).itemsize
        + acc * jnp.dtype(cfg.plan.acc_dtype).itemsize
    )


def _output_reduce_operands(records: jax.Array, rows: jax.Array, cfg):
    """`_output_reduce_kernel`'s operands, their specs and its scratch."""
    num_tokens, batch = cfg.spec.num_tokens, cfg.plan.tokens_per_batch
    if num_tokens > batch or cfg.topk_weights_record_size != cfg.spec.topk + 2:
        raise ValueError(f"unexpected output reduction layout {cfg}")
    operands = (
        pltpu.with_memory_space_constraint(records, pltpu.HBM),
        pltpu.with_memory_space_constraint(rows, pltpu.HBM),
    )
    scratch = [
        pltpu.VMEM(
            (batch, cfg.spec.topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes),
            cfg.spec.in_dtype,
        ),
        pltpu.VMEM((batch, cfg.stride, cfg.acc_packing, cfg.lanes), cfg.plan.acc_dtype),
        pltpu.SMEM((records.size,), jnp.int32),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    return operands, [pl.BlockSpec(memory_space=pl.ANY)] * 2, scratch


def _output_reduce(
    records: jax.Array, rows: jax.Array, cfg: tk_combine_config.Config
) -> jax.Array:
    """[tokens, hidden]: each of this rank's tokens' top-k rows, weighted by
    `records` (`dispatch_metadata`) and summed, as tokamax's output
    reduction computes them."""
    operands, in_specs, scratch = _output_reduce_operands(records, rows, cfg)
    return pl.pallas_call(
        functools.partial(_output_reduce_kernel, cfg=cfg),
        out_shape=jax.ShapeDtypeStruct(
            (cfg.spec.num_tokens, cfg.spec.hidden_size), cfg.spec.out_dtype
        ),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name="routing_moe_output_reduce",
    )(*operands)


def _output_reduce_all_gather(
    records: jax.Array,
    rows: jax.Array,
    cfg: tk_combine_config.Config,
    row: jax.Array,
    qs,
    side: staged_tp32.Side | None = None,
    valid_rows: jax.Array | None = None,
):
    """`_output_reduce` all-gathered over the 32 ranks by staged_tp32 in the
    same kernel ([32, tokens, hidden]; row, qs: staged_tp32.all_gather's):
    the reduction runs while the gather's entry barrier is in flight, and
    its rows go straight to the gather's buffer. With `side` (the shared
    expert, `_shared_expert_side`), returns the side's output: the gathered
    rows + the gated shared expert, [tokens, hidden]; valid_rows: the side's
    count of valid rows (`staged_tp32.produce_and_all_gather`)."""
    operands, in_specs, scratch = _output_reduce_operands(records, rows, cfg)

    def produce(records_hbm, rows_hbm, rows_vmem, acc_vmem, weights_smem, sems, out):
        _output_reduce_kernel(
            records_hbm, rows_hbm, out, rows_vmem, acc_vmem, weights_smem, sems, cfg=cfg
        )

    shape = (cfg.spec.num_tokens, cfg.spec.hidden_size)
    return staged_tp32.produce_and_all_gather(
        produce,
        operands,
        in_specs,
        shape,
        cfg.spec.out_dtype,
        row,
        qs,
        scratch_shapes=scratch,
        # The output reduction's own setting (`_output_reduce`); it covers
        # the gather's stages too, whose blocks the layout table bounds.
        disable_bounds_checks=True,
        # Named as the staged gather it is: trace readers end a MoE layer there.
        name=f"staged_all_gather_output_reduce-r_{shape[0]}-h_{shape[1]}"
        + ("-shared_expert" if side is not None else ""),
        side=side,
        valid_rows=valid_rows,
    )


# The two TensorCores of a chip split the shared expert: each streams and runs
# the gate_up of half of the intermediate dim and the down of half of the
# output columns (over the whole intermediate dim), swapping SiLU*up halves and
# output columns over the chip, so each core streams half the weights.
_SHARED_PARTS = 2
# Where the shared expert's steps run beside the gather: per round of the
# lanes' stages (gate_up chunks, down strips), the down strips only once every
# chunk ran; the rest after the gather. Set for Qwen3.8's 4 chunks and 4 strips
# per core (other shapes run correctly, the leftovers after the gather).
_SHARED_ROUNDS = ((2, 0), (2, 2), (0, 2))
# Output columns per down strip: half a combine column range.
_SHARED_DOWN_STRIP = 1024

# Weight units (4 MiB at Qwen3.8's shapes) in flight: enough for the stream's
# full rate, few enough that the unit needed next lands soon. Outstanding
# units share the DMA engine, so with 4 the last gate_up chunk (issued at
# entry) lands among the first down strips. 64-row launch alone on 32 devices,
# window 4 / 3 / 2: 20.5 / 19.0 / 19.3 us; entered last by one chip (its peers
# already waiting), that chip's own time 20.3 / 17.6 / 19.0 us.
_SHARED_WINDOW = 3


# Output rows (one bf16 sublane tile) and columns the combine adds at a time.
_COMBINE_ROWS = 16
_COMBINE_COLS = 2048


def _shared_parts(hidden: int, intermediate: int) -> int:
    """_SHARED_PARTS where each core's half is whole gate_up chunks and whole
    combine column ranges, else 1 (each core runs the whole expert)."""
    whole = (
        hidden % (_SHARED_PARTS * _COMBINE_COLS) == 0
        and intermediate % (_SHARED_PARTS * shared_expert_stream.Spec.chunk) == 0
    )
    return _SHARED_PARTS if whole else 1


def shared_expert_combines(num_tokens: int, ep_size: int) -> bool:
    """Whether `_shared_expert_side`'s combine takes `num_tokens` replicated
    tokens over `ep_size` ranks: each rank's rows divide an output row tile,
    so a tile is whole ranks' blocks. Plain // and %: asked under
    torch.compile."""
    per_rank = num_tokens // ep_size
    return per_rank > 0 and _COMBINE_ROWS % per_rank == 0


# The shared expert's operands (gate, w13, w13_scale, w2), and with the next
# layer's input norm also the residual [T, hidden] and that norm's weight.
SHARED_EXPERT_OPERANDS = 4
SHARED_EXPERT_NORM_OPERANDS = 6


def _valid_tiles(n_valid, num_tokens: int):
    """The output row tiles holding rows [0, n_valid) (n_valid: an int32 [1]
    ref), at least one; None (every tile) without a count."""
    if n_valid is None:
        return None
    tiles = num_tokens // _COMBINE_ROWS
    return jnp.clip((n_valid[0] + _COMBINE_ROWS - 1) // _COMBINE_ROWS, 1, tiles)


def _per_tile(num_tokens: int, tiles, body, padding_body, done=None) -> None:
    """body(t, rows) for each output row tile t, padding_body(t, rows)
    instead for the tiles past `tiles` (`_valid_tiles`; None: every tile is
    valid), then done(t, rows) for either."""
    for t in range(num_tokens // _COMBINE_ROWS):
        rows = slice(t * _COMBINE_ROWS, (t + 1) * _COMBINE_ROWS)
        if tiles is None or t == 0:
            body(t, rows)
        else:
            pl.when(t < tiles)(functools.partial(body, t, rows))
            pl.when(t >= tiles)(functools.partial(padding_body, t, rows))
        if done is not None:
            done(t, rows)


def _combine_cols(prog, gate_ref, num_tokens, c, block, out_ref, ss=None, tiles=None):
    """out_ref[:, column range c] (c an int or a traced index) = the gathered
    routed rows (`block(m)`: mesh index m's) + the gated expert
    (`prog.output`, gate_ref [T, 1] or on every lane of [T, 128]), an output
    row tile at a time, as upstream's shared + routed add rounds them. With ss
    ([column ranges, T, 1] f32), out_ref holds the residual on entry and gets
    residual + that sum rounded to bf16, and ss[c] its rows' sum of squares
    (`_norm`). Row tiles past `tiles` (`_valid_tiles`) hold only padding
    tokens: zeros, or with ss the residual."""
    lo = c * _COMBINE_COLS
    cols = pl.ds(lo if isinstance(lo, int) else pl.multiple_of(lo, 128), _COMBINE_COLS)
    per_rank = num_tokens // staged_tp32.NUM_DEVICES
    ranks = _COMBINE_ROWS // per_rank  # mesh indices per output row tile

    def tile(t, rows):
        routed = jnp.concatenate(
            [block(t * ranks + i)[:, cols] for i in range(ranks)], axis=0
        )
        out = prog.output(gate_ref[rows, :1], rows, cols) + routed
        if ss is None:
            out_ref[rows, cols] = out
            return
        new = (
            out.astype(jnp.float32) + out_ref[rows, cols].astype(jnp.float32)
        ).astype(out_ref.dtype)
        out_ref[rows, cols] = new
        new = new.astype(jnp.float32)
        ss[c, rows] = jnp.sum(new * new, axis=1, keepdims=True)

    def padding(t, rows):
        if ss is None:
            out_ref[rows, cols] = jnp.zeros(
                (_COMBINE_ROWS, _COMBINE_COLS), out_ref.dtype
            )

    _per_tile(num_tokens, tiles, tile, padding)


def _norm(out_ref, ss, normed, weight, eps, tile_done=None, tiles=None):
    """normed = out_ref's RMS norm (ss: its rows' sums of squares per combine
    column range, added in column order whatever order they were computed in)
    times (weight + 1): the next layer's input norm as
    layers/adapter/ir_ops.fused_add_rms_norm computes it. Row tiles past
    `tiles` (`_valid_tiles`) get zeros. tile_done(t, rows) runs once output
    row tile t is written."""
    num_tokens, hidden = out_ref.shape

    def tile(t, rows):
        sum_sq = ss[0, rows]
        for c in range(1, hidden // _COMBINE_COLS):
            sum_sq = sum_sq + ss[c, rows]
        inv = jax.lax.rsqrt(sum_sq / hidden + eps)
        for c in range(0, hidden, _COMBINE_COLS):
            cols = slice(c, c + _COMBINE_COLS)
            w = weight[cols].reshape(1, _COMBINE_COLS).astype(jnp.float32) + 1.0
            normed[rows, cols] = (
                out_ref[rows, cols].astype(jnp.float32) * inv * w
            ).astype(normed.dtype)

    def padding(t, rows):
        normed[rows, :] = jnp.zeros((_COMBINE_ROWS, hidden), normed.dtype)

    _per_tile(num_tokens, tiles, tile, padding, tile_done)


def _shared_expert_side(
    x: jax.Array,
    shared: tuple,
    slots: tuple[int, int],
    norm_eps: float | None = None,
) -> staged_tp32.Side:
    """The shared expert (`shared_expert_stream`, slots = its (gate_up, down)
    slots) as a staged gather's `Side`: shared = (gate [T, 1] or on every lane
    of [T, 128], w13, w13_scale, w2) as `shared_expert_stream.shared_expert`
    takes them. The kernel's output is the gathered routed rows + the gated
    expert [T, hidden], as upstream's shared + routed add rounds them. With
    (residual [T, hidden], norm weight [hidden]) after them and `norm_eps`,
    its outputs are the next layer's input: (residual + that sum, its Gemma
    RMS norm) (`_combine_cols`, `_norm`)."""
    gate, w13, w13_scale, w2, *next_norm = shared
    if bool(next_norm) != (norm_eps is not None):
        raise ValueError("routing_moe: the next norm needs its weights and epsilon")
    spec = shared_expert_stream.spec_for(
        x,
        w2,
        strip=_SHARED_DOWN_STRIP,
        gate_up_slots=slots[0],
        down_slots=slots[1],
        window=_SHARED_WINDOW,
        parts=_shared_parts(x.shape[1], w2.shape[0]),
    )
    operands, _ = zip(*shared_expert_stream.operands(x, gate, w13, w13_scale, w2))
    # Every operand in HBM, x, gate and the norm weight DMA'd by the program
    # itself: VMEM operands would be copied in, and waited for, before the
    # kernel's first instruction (the gather's entry signals, the weights).
    in_specs = (pl.BlockSpec(memory_space=pl.ANY),) * len(operands)
    if spec.parts not in (1, 2):
        raise ValueError(f"routing_moe: {spec.parts} shared-expert parts")
    # Split, each core uses the half its chip peer computed: x and the weights
    # are the same on both (replicated tokens, a replicated shared expert).
    split = spec.parts == 2
    scratch = shared_expert_stream.scratch_shapes(spec)
    n_stream = len(scratch)
    if split:
        # Semaphores of the swaps with the chip's other core: SiLU*up halves
        # (send, recv), then down strips (send, recv).
        scratch += [pltpu.SemaphoreType.DMA((1,))] * 2
        scratch += [pltpu.SemaphoreType.DMA((spec.strips,))] * 2
    num_tokens, hidden = x.shape
    if next_norm:
        operands = (*operands, *next_norm)
        in_specs += (pl.BlockSpec(memory_space=pl.ANY),) * 2
        scratch += [
            pltpu.SemaphoreType.DMA((1,)),
            # rows' sums of squares per combine column range
            pltpu.VMEM((hidden // _COMBINE_COLS, num_tokens, 1), jnp.float32),
        ]
    # x, gate (and the norm weight) in VMEM, and their copies' semaphores.
    inputs = [x, gate, *next_norm[1:]]
    scratch += [pltpu.VMEM(a.shape, a.dtype) for a in inputs]
    scratch.append(pltpu.SemaphoreType.DMA((len(inputs),)))
    # The outputs are built in VMEM and copied to HBM as they are final: the
    # sum a combine column range at a time, the norm an output row tile at a
    # time (Mosaic would copy VMEM outputs out after the body, unhidden).
    n_out = 2 if next_norm else 1
    scratch += [pltpu.VMEM(x.shape, jnp.bfloat16)] * n_out
    scratch.append(pltpu.SemaphoreType.DMA((x.shape[1] // _COMBINE_COLS,)))
    if next_norm:
        scratch.append(pltpu.SemaphoreType.DMA((x.shape[0] // _COMBINE_ROWS,)))
    rounds, g, d = [], 0, 0  # [(gate_up chunks, down strips)] per round
    for n_g, n_d in _SHARED_ROUNDS:
        g_hi = min(g + n_g, spec.chunks)
        d_hi = min(d + n_d, spec.strips) if g_hi == spec.chunks else d
        rounds.append(((g, g_hi), (d, d_hi)))
        g, d = g_hi, d_hi
    if spec.part_cols % _COMBINE_COLS or _COMBINE_COLS % spec.strip:
        raise ValueError(
            f"routing_moe: no combine of {spec.part_cols} columns per core in "
            f"down strips of {spec.strip}"
        )
    per_combine = _COMBINE_COLS // spec.strip  # strips per combine column range
    part_combines = spec.part_cols // _COMBINE_COLS
    if not shared_expert_combines(num_tokens, staged_tp32.NUM_DEVICES):
        raise ValueError(
            f"routing_moe: no shared-expert combine for {num_tokens} tokens"
        )

    def program(x_hbm, w13_hbm, scale_hbm, w2_hbm, gate_hbm, *rest, row, n_valid=None):
        tiles = _valid_tiles(n_valid, num_tokens)
        ss = None
        if next_norm:
            residual, weight_hbm, *rest = rest
            *rest, out_hbm, normed_hbm = rest
            *rest, out_ref, normed, out_sems, norm_sems = rest
        else:
            *rest, out_hbm = rest
            *rest, out_ref, out_sems = rest
        *rest, in_sems = rest
        in_refs, rest = rest[len(rest) - len(inputs) :], rest[: len(rest) - len(inputs)]
        copies = [
            pltpu.make_async_copy(src, dst, in_sems.at[i])
            for i, (src, dst) in enumerate(
                zip((x_hbm, gate_hbm, *([weight_hbm] if next_norm else [])), in_refs)
            )
        ]
        for copy in copies:  # x first: `prepare` waits for it
            copy.start()
        x_ref, gate_ref = in_refs[:2]
        weight = in_refs[2] if next_norm else None
        if next_norm:
            *rest, sem, ss = rest
            # The residual waits in the output until the combine adds to it.
            res_copy = pltpu.make_async_copy(residual, out_ref, sem.at[0])
            res_copy.start()
        scratch_refs, swap = rest[:n_stream], rest[n_stream:]
        part = staged_tp32.core_of(row) if split else 0
        prog = shared_expert_stream.Program(
            spec, x_ref, w13_hbm, scale_hbm, w2_hbm, *scratch_refs, part=part
        )
        peer = staged_tp32.chip_peer(row) if split else None
        sends, done = [], set()

        def swap_copy(cols_of, ref, i, k=0):
            """The copy of ref[:, cols_of(k)] to the same columns of the other
            core's ref, on swap semaphores i (send) and i + 1 (recv)."""
            return pltpu.make_async_remote_copy(
                ref.at[:, cols_of(k)],
                ref.at[:, cols_of(k)],
                swap[i].at[k],
                swap[i + 1].at[k],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def gate_up(lo, hi):
            prog.gate_up_steps(lo, hi)
            if split and hi == spec.chunks and "act" not in done:
                done.add("act")
                sends.append(swap_copy(lambda k: prog.part_act_cols(), prog.act, 0))
                sends[-1].start()

        # The same program run by the other core: its columns.
        other = dataclasses.replace(prog, part=1 - part)

        def down(k):
            if split and "peer_act" not in done:
                done.add("peer_act")
                peer_act = prog.act.at[:, other.part_act_cols()]
                pltpu.make_async_copy(peer_act, peer_act, swap[1].at[0]).wait()
            prog.down_step(k)
            done.add(k)
            if split:
                sends.append(swap_copy(prog.strip_cols, prog.out, 2, k))
                sends[-1].start()

        writes = []

        def write_cols(c):
            """Starts the copy of out_ref's column range c (an int or a traced
            index) to the output."""
            lo = c * _COMBINE_COLS
            cols = pl.ds(
                lo if isinstance(lo, int) else pl.multiple_of(lo, 128), _COMBINE_COLS
            )
            writes.append(
                pltpu.make_async_copy(
                    out_ref.at[:, cols], out_hbm.at[:, cols], out_sems.at[c]
                )
            )
            writes[-1].start()

        def write_tile(t, rows):
            writes.append(
                pltpu.make_async_copy(
                    normed.at[rows], normed_hbm.at[rows], norm_sems.at[t]
                )
            )
            writes[-1].start()

        prog.start()
        yield
        copies[0].wait()
        prog.prepare()
        yield
        for (g_lo, g_hi), (d_lo, d_hi) in rounds:
            gate_up(g_lo, g_hi)
            for k in range(d_lo, d_hi):
                down(k)
            yield []
        gate_up(g, spec.chunks)
        block = yield staged_tp32.GATHERED
        for copy in copies[1:]:
            copy.wait()
        if next_norm:
            res_copy.wait()
        # This core's column ranges and the other's, alternately: the other's
        # strips arrive while this core computes its own.
        for i in range(part_combines):
            strips = range(i * per_combine, (i + 1) * per_combine)
            for k in strips:
                if k not in done:
                    down(k)
            _combine_cols(
                prog,
                gate_ref,
                num_tokens,
                part * part_combines + i,
                block,
                out_ref,
                ss,
                tiles,
            )
            write_cols(part * part_combines + i)
            if not split:
                continue
            for k in strips:
                cols = prog.out.at[:, other.strip_cols(k)]
                pltpu.make_async_copy(cols, cols, swap[3].at[k]).wait()
            _combine_cols(
                prog,
                gate_ref,
                num_tokens,
                (1 - part) * part_combines + i,
                block,
                out_ref,
                ss,
                tiles,
            )
            write_cols((1 - part) * part_combines + i)
        if next_norm:
            _norm(out_ref, ss, normed, weight, norm_eps, write_tile, tiles)
        for c in sends:
            c.wait_send()
        for c in writes:
            c.wait()

    out = pltpu.HBM(x.shape, jnp.bfloat16)
    return staged_tp32.Side(
        operands=tuple(operands),
        in_specs=tuple(in_specs),
        scratch_shapes=tuple(scratch),
        out_shapes=(out,) * n_out,
        program=program,
        with_row=True,
        out_specs=(pl.BlockSpec(memory_space=pl.ANY),) * n_out,
    )


def _side_bytes(
    rows: int, hidden: int, intermediate: int, slots: tuple[int, int], next_norm=False
):
    """VMEM bytes of `_shared_expert_side`: its scratch, x, its outputs'
    staging and (next_norm) the norm weight and the rows' sums of squares."""
    spec = shared_expert_stream.Spec(
        rows,
        hidden,
        intermediate,
        strip=_SHARED_DOWN_STRIP,
        gate_up_slots=slots[0],
        down_slots=slots[1],
        parts=_shared_parts(hidden, intermediate),
    )
    outputs = (2 if next_norm else 1) * rows * hidden * 2
    # The weight: one sublane tile; the sums: [rows, 1] f32 per combine column
    # range, on whole lane tiles.
    sums = (hidden // _COMBINE_COLS) * rows * 128 * 4
    norm = 16 * hidden * 2 + sums if next_norm else 0
    return shared_expert_stream.vmem_bytes(spec) + rows * hidden * 2 + outputs + norm


def _shared_expert_bytes(x: jax.Array, shared: tuple, slots: tuple[int, int]) -> int:
    """VMEM bytes of `_shared_expert_side`."""
    return _side_bytes(
        x.shape[0],
        x.shape[1],
        shared[3].shape[0],
        slots,
        len(shared) == SHARED_EXPERT_NORM_OPERANDS,
    )


# (gate_up, down) weight slots, most first, for the shared expert beside the
# gather: a gate_up slot holds one chunk's gate and up columns, a down slot one
# strip of output columns over the whole intermediate dim. Fewer slots than
# _SHARED_WINDOW narrow the window.
# (4, 3) is left out: no faster than (4, 2) at 128 rows (probe j-77df7c50).
_SHARED_SLOTS = ((4, 4), (4, 2), (3, 2), (2, 2), (2, 1))


def shared_expert_fits(
    num_tokens: int,
    hidden: int,
    intermediate: int,
    ep: int,
    picks: int,
    next_norm: bool = False,
) -> bool:
    """Whether `_routed_and_shared` fits a bucket of `num_tokens` tokens with
    a shared expert of `intermediate` (next_norm: and the next layer's input
    norm) beside the staged gather, at its fewest slots, with the output
    reduction's scratch bounded by its 16-token batch of `picks` bf16 rows per
    token and their f32 sums."""
    reduce_bound = 16 * picks * hidden * 2 + 16 * hidden * 4
    side = _side_bytes(num_tokens, hidden, intermediate, _SHARED_SLOTS[-1], next_norm)
    return staged_tp32.all_gather_fits(
        (num_tokens // ep, hidden),
        jnp.bfloat16,
        range(staged_tp32.NUM_DEVICES),  # beside a side: q order, no staging copy
        reduce_bound + side,
        staged_tp32.SIDE_VMEM_LIMIT_BYTES,
    )


def _routed_and_shared(
    x,
    records,
    rows,
    reduce_cfg,
    shape,
    ep_shard_idx,
    gather_layout,
    shared,
    norm_eps=None,
    valid_rows=None,
):
    """The routed output all-gathered with the shared expert beside the
    gather (`_replicated_moe_local`'s `shared`), summed as upstream's shared
    + routed add rounds them; with valid_rows (int32 [1]: rows [0, n) carry
    tokens), the row tiles past those come out as padding (`_combine_cols`)."""
    if gather_layout is None:
        raise ValueError("routing_moe: the shared expert needs the staged gather")
    table, qs = gather_layout
    reduce_bytes = _output_reduce_vmem_bytes(reduce_cfg)
    for slots in _SHARED_SLOTS:
        if staged_tp32.all_gather_fits(
            shape,
            x.dtype,
            range(staged_tp32.NUM_DEVICES),  # beside a side: q order, no staging copy
            reduce_bytes + _shared_expert_bytes(x, shared, slots),
            staged_tp32.SIDE_VMEM_LIMIT_BYTES,
        ):
            break
    else:
        raise ValueError(
            f"routing_moe: the shared expert of {x.shape[0]} tokens does not fit "
            "beside the staged gather"
        )
    row = jnp.asarray(table)[ep_shard_idx[0]]
    return _output_reduce_all_gather(
        records,
        rows,
        reduce_cfg,
        row,
        qs,
        side=_shared_expert_side(x, shared, slots, norm_eps),
        valid_rows=valid_rows,
    )


# VMEM `_routed_front` may take from routing_gmm's pipeline for the router's
# operands, the dispatch arrays and the counts: ~0.1 MiB at 128 tokens and
# 512 experts.
_FRONT_MAX_VMEM_BYTES = 1 << 20


def _received_rows(records_smem, num_tokens: int, picks: int) -> jax.Array:
    """Rows remote scatter lands on this rank: its tokens' picks (one per
    slice) whose weight in the records is not zero. `_dispatch` routes a
    pick of zero weight to the skip id and every other pick to its expert,
    whose device sends its row; the records hold each weight's bf16 bits in
    both halves of a word, so this matches when the picks' weights are
    bf16 values (`_route` rounds the router's to its weights dtype)."""
    record = picks + 2
    received = jnp.int32(0)
    for t in range(num_tokens):
        for k in range(picks):
            word = records_smem[t * record + 2 + k]
            received += ((word & 0x7FFF) != 0).astype(jnp.int32)
    return received


def _routed_front_kernel(
    x_hbm,
    logits_hbm,
    padding_hbm,
    shard_ref,
    group_offset_ref,
    weights_hbm,
    *refs,
    gmm_cfg,
    pack_cfg,
    router: "Router",
    tokens_per_rank: int,
    split: int,
    counting: bool,
):
    """input_pack, the router's picks and their dispatch arrays
    (`_routed_kernel`) and routing_gmm with remote scatter in one kernel.
    The entry barrier's signals go out first and fly while the kernel routes;
    the first expert weights then stream in while it packs x
    (routing_gmm_known_rows.run_pipeline's `before_prologue`). Each device
    waits for the rows its records say it receives (routing_gmm_known_rows)
    instead of exchanging row counts with every peer: the staged gather that
    consumes the rows opens with its own barrier. Rows of peers that pass the
    barrier while this device routes and packs count on `recv_sem`, held for
    the whole kernel. With `counting`, the counts ref (an input) gets one
    added in place per picked expert in its rows from the row ref's first
    entry on (`dispatch_metadata`)."""
    counts_row_ref, counts_ref = refs[:2] if counting else (None, None)
    refs = refs[2:] if counting else refs
    rows_hbm, records_hbm, x_compact_hbm = refs[:3]
    refs = refs[3:]
    metadata_ref, logits_ref, padding_ref, dispatch_vmem, dispatch_smem = refs[:5]
    x_vmem, sems, recv_sem = refs[-3:]
    counts_vmem = refs[5] if counting else None
    group_sizes, scatter, gather, records = (m.reshape(m.size) for m in dispatch_smem)

    routing_gmm_known_rows.signal_peers(gmm_cfg)
    started = [
        pltpu.make_async_copy(logits_hbm, logits_ref, sems.at[0]),
        pltpu.make_async_copy(padding_hbm, padding_ref, sems.at[1]),
    ]
    if counting:
        mine = counts_ref.at[pl.ds(counts_row_ref[0], counts_vmem.shape[0])]
        started.append(pltpu.make_async_copy(mine, counts_vmem, sems.at[2]))
    for copy in started:
        copy.start()
    # x comes in behind the router's operands, before the first expert
    # weights claim HBM's bandwidth (`before_prologue` below).
    fetch_x = pltpu.make_async_copy(x_hbm, x_vmem, sems.at[6])
    fetch_x.start()
    for copy in started:
        copy.wait()
    _routed_kernel(
        shard_ref,
        logits_ref,
        padding_ref,
        *dispatch_vmem,
        topk=router.topk,
        weights_dtype=jnp.dtype(router.weights_dtype),
        num_experts=logits_ref.shape[1],
        tokens_per_rank=tokens_per_rank,
        split=split,
    )
    copies = [
        pltpu.make_async_copy(v, m, sems.at[i])
        for i, (v, m) in enumerate(zip(dispatch_vmem, dispatch_smem, strict=True))
    ]
    copies.append(pltpu.make_async_copy(dispatch_vmem[3], records_hbm, sems.at[4]))
    if counting:
        # dispatch_vmem[0]: the group sizes, [rows, LANES] over the experts.
        counts_vmem[...] += (dispatch_vmem[0][...] > 0).astype(jnp.int32)
        copies.append(pltpu.make_async_copy(counts_vmem, mine, sems.at[5]))
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()
    in_hbm_ref = dataclasses.replace(
        weights_hbm, x=x_compact_hbm, gather_idx=gather, scatter_idx=scatter
    )

    def pack(**scratch):
        fetch_x.wait()
        tk_pack._input_pack_kernel(x_vmem, x_compact_hbm, cfg=pack_cfg, **scratch)

    routing_gmm_known_rows.run_pipeline(
        tk_metadata.MetadataInputs(
            group_sizes=group_sizes, group_offset=group_offset_ref
        ),
        in_hbm_ref,
        rows_hbm,
        metadata_ref,
        cfg=gmm_cfg,
        received_rows=lambda: _received_rows(
            records, tokens_per_rank, router.topk * split
        ),
        recv_sem=recv_sem,
        # x is packed while the first expert weights stream in.
        before_prologue=lambda: pl.run_scoped(pack, **tk_pack._scratch_types(pack_cfg)),
    )


def _vmem_bytes(*types) -> int:
    """VMEM bytes of scratch `types` (others count none), each 2-D or more,
    its last two dims padded to whole (sublane, lane) tiles of its dtype."""
    total = 0
    for t in types:
        if getattr(t, "memory_space", None) != pltpu.VMEM:
            continue
        *major, rows, lanes = t.shape
        itemsize = jnp.dtype(t.dtype).itemsize
        sublanes = 8 * max(1, 4 // itemsize)
        padded = pl.cdiv(rows, sublanes) * sublanes * pl.cdiv(lanes, LANES) * LANES
        total += int(np.prod(major, dtype=np.int64)) * padded * itemsize
    return total


def _input_pack_config(
    x: jax.Array, out_format, plan
) -> tk_pack_config.InputPackConfig:
    """The config tokamax's input_pack resolves for x (pack/kernel.py)."""
    resolved_format = tk_out_format.ResolvedActivationFormat.create(
        out_format,
        default_dtype=x.dtype,
        default_quant=tk_out_format.ResolvedSubchannel(
            block_size=tk_out_format.tile_size
        ),
    )
    spec = tk_pack_spec.InputPackSpec.create(
        batch_size=x.shape[0],
        dim_size=x.shape[1],
        in_dtype=x.dtype,
        out_format=resolved_format,
    )
    tpu_info = extended_tpu_info.get_extended_tpu_info()
    resolved = tk_pack_plan.ResolvedInputPackPlan.create(
        plan, spec=spec, tpu_info=tpu_info
    )
    return tk_pack_config.InputPackConfig.create(
        spec=spec, plan=resolved, tpu_info=tpu_info
    )


def _routed_front(
    x,
    logits,
    padding,
    w,
    w2,
    shard,
    group_offset,
    *,
    cfg: tk_config.RoutingMoEConfig,
    router: "Router",
    tokens_per_rank: int,
    split: int,
    counts: jax.Array | None,
    counts_row: jax.Array | None = None,
):
    """`_routed_front_kernel` on this rank's tokens x [T, H], router logits
    [T, E] and padding mask [T]: (routing_gmm's output rows, their spec, the
    output reduction's records, then the counts updated or None), the arrays
    input_pack, `routed_dispatch_metadata` and routing_gmm give apart; or
    None when its parts would not run as they run apart, or when the router's
    weights are not bf16 (the rows a rank waits for are counted from their
    bf16 bits: `_received_rows`). The caller must follow it with a collective
    over the EP group: that is the call's closing synchronisation, which the
    next call's entry barrier relies on."""
    num_tokens, num_experts = logits.shape
    pack_cfg = _input_pack_config(x, cfg.gmm_in_format, cfg.plan.pack_plan)
    if (
        # Whole pack tiles: the pack reads x from a VMEM copy of exactly T rows.
        num_tokens % pack_cfg.plan.tile_rows
        or not routed_supported(logits.dtype, num_experts)
        or jnp.dtype(router.weights_dtype) != jnp.bfloat16
    ):
        return None
    padding = padding.astype(jnp.int32).reshape(1, num_tokens)

    # The operands' specs, as the unfused path computes them.
    def front():
        x_compact = tk_pack.input_pack(x, cfg.gmm_in_format, plan=cfg.plan.pack_plan)
        arrays = routed_dispatch_metadata(
            logits,
            padding,
            shard,
            topk=router.topk,
            tokens_per_rank=tokens_per_rank,
            split=split,
            weights_dtype=router.weights_dtype,
            counts=counts,
        )
        return x_compact, arrays

    x_compact, arrays = jax.eval_shape(front)
    group_sizes, scatter, gather, records = arrays[:4]
    if pack_cfg.spec.out_spec != x_compact.spec:
        raise ValueError(f"input_pack resolves {x_compact.spec}, not {pack_cfg.spec}")
    gather_arg = jax.eval_shape(lambda g: tk_arg.RoutingWrapper.create(g), gather)
    scatter_arg = jax.eval_shape(
        lambda s: tk_arg.RoutingWrapper.create(s, remote_axis=cfg.spec.ep_axis), scatter
    )
    # The dispatch kernel's output shapes (`_dispatch_call`).
    dispatch_2d = [
        (pl.cdiv(a.size, LANES), LANES) for a in (group_sizes, scatter, gather, records)
    ]
    front_vmem = [
        pltpu.VMEM(logits.shape, logits.dtype),
        pltpu.VMEM(padding.shape, padding.dtype),
        tuple(pltpu.VMEM(s, jnp.int32) for s in dispatch_2d),
        tuple(pltpu.SMEM(s, jnp.int32) for s in dispatch_2d),
    ]
    if counts is not None:
        front_vmem.append(pltpu.VMEM(dispatch_2d[0], jnp.int32))
    # VMEM held beside the pipeline: the front's and x's (fetched at the
    # kernel's entry and packed from there) for the whole kernel, and the
    # pack's scratch, which lives inside the pipeline's scope; its compact
    # output buffer is laid out in whole (packing, lanes) tiles.
    x_vmem = pltpu.VMEM(x.shape, x.dtype)
    front_bytes = _vmem_bytes(*front_vmem[:2], *front_vmem[2], *front_vmem[4:])
    side_bytes = _vmem_bytes(x_vmem) + sum(
        int(np.prod(t.shape)) * jnp.dtype(t.dtype).itemsize
        for t in tk_pack._scratch_types(pack_cfg).values()
        if getattr(t, "memory_space", None) == pltpu.VMEM
    )
    gmm_cfg = routing_gmm_known_rows.configure(
        x_compact.spec,
        w,
        w2,
        gather_arg.spec,
        scatter_arg.spec,
        group_sizes.size,
        fuse_act=cfg.spec.activation,
        out_format=cfg.gmm_out_format,
        custom_plan=cfg.plan.gmm_plan,
        extra_vmem_bytes=front_bytes + side_bytes,
    )
    if front_bytes > _FRONT_MAX_VMEM_BYTES or gmm_cfg is None:
        return None
    # The kernel hands routing_gmm its indices in SMEM and x in HBM.
    if not gmm_cfg.plan.smem_indices or gmm_cfg.plan.prefetched_x:
        return None
    weights = tk_memory_ref.PipelineInputs(
        x=None, w=tk_gmm._weight_ref(w), w2=tk_gmm._weight_ref(w2)
    ).with_memory_constraints()
    out_type = [
        pltpu.HBM(gmm_cfg.out.spec.physical_compact_shape, gmm_cfg.out.spec.dtype),
        pltpu.HBM(dispatch_2d[3], jnp.int32),
        # The packed x: HBM scratch of the kernel, given as an output (Pallas
        # TPU has no HBM scratch here).
        pltpu.HBM(x_compact.data.shape, x_compact.data.dtype),
    ]
    operands = [
        pltpu.with_memory_space_constraint(x, pltpu.HBM),
        pltpu.with_memory_space_constraint(logits, pltpu.HBM),
        pltpu.with_memory_space_constraint(padding, pltpu.HBM),
        pltpu.with_memory_space_constraint(shard.astype(jnp.int32), pltpu.SMEM),
        pltpu.with_memory_space_constraint(
            jnp.atleast_1d(group_offset).astype(jnp.int32), pltpu.SMEM
        ),
        weights,
    ]
    # Updated in place (`dispatch_metadata`).
    if counts is not None:
        _check_counts(counts, num_experts)
    counts_ref = None if counts is None else jax.new_ref(counts, memory_space=pltpu.HBM)
    if counts_ref is not None:
        operands += [
            pltpu.with_memory_space_constraint(_counts_row(counts_row), pltpu.SMEM),
            counts_ref,
        ]
    outs = pl.kernel(
        functools.partial(
            _routed_front_kernel,
            gmm_cfg=gmm_cfg,
            pack_cfg=pack_cfg,
            router=router,
            tokens_per_rank=tokens_per_rank,
            split=split,
            counting=counts is not None,
        ),
        mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
        out_type=tuple(out_type),
        scratch_types=(
            tk_metadata.SortedMetadataRef.create_scratch_types(gmm_cfg),
            *front_vmem,
            x_vmem,
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA(()),
        ),
        compiler_params=routing_gmm_known_rows.compiler_params(
            gmm_cfg, front_bytes + side_bytes
        ),
        name=gmm_cfg.kernel_name,
        metadata=gmm_cfg.kernel_metadata,
    )(*operands)
    rows, records = outs[0], outs[1].reshape(-1)
    return (
        rows,
        gmm_cfg.out.spec,
        records,
        None if counts_ref is None else jax.freeze(counts_ref),
    )


@dataclasses.dataclass(frozen=True)
class Router:
    """A softmax router that picks `topk` experts, renormalizes their
    weights and rounds them to `weights_dtype` (`_route`), run in the
    dispatch kernel."""

    topk: int
    weights_dtype: Any


def _replicated_moe_local(
    x: jax.Array,
    a: jax.Array,
    b: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    ep_shard_idx: jax.Array,
    *,
    cfg: tk_config.RoutingMoEConfig,
    gather_layout=None,
    split: int = 1,
    router: Router | None = None,
    shared: tuple = (),
    norm_eps: float | None = None,
    counts: jax.Array | None = None,
    counts_row: jax.Array | None = None,
    fused_front: bool = True,
):
    """tokamax's per-device routing MoE (modular._routing_moe_local) for
    replicated tokens with remote scatter: the sort, group sizes, row maps
    and the output reduction's weight records come from one kernel
    (`dispatch_metadata`) instead of ~17 XLA ops, and the output reduction
    sums only this rank's tokens (`_output_reduce`). With `gather_layout`
    (staged_tp32.layout of the mesh) the output all-gather runs on
    staged_tp32 instead of XLA's ring. With `split` > 1 the weights hold
    expert slices and the picks are the whole experts' (module doc).

    `a`, `b` are the picks' weights and ids [T, K], or with `router` the
    router logits [T, E] and padding mask [T] (`routed_dispatch_metadata`).
    With `shared` (gate [T, 1], w13, w13_scale, w2: `shared_expert_stream`)
    the replicated shared expert's weights stream beside the staged gather,
    and the result is routed + gated shared expert; with the residual and the
    next layer's input norm weight after them and `norm_eps`, that layer's
    input (`_shared_expert_side`). With `counts` and `counts_row`
    (`dispatch_metadata`), the counts the dispatch kernel updated follow the
    result. With `router` and `fused_front`, input_pack, the dispatch and
    routing_gmm run as one kernel where they can (`_routed_front`).
    """
    num_tokens = x.shape[0]
    topk = b.shape[1] if router is None else router.topk
    local_experts = w1.shape[0]
    ep = jax.lax.axis_size(cfg.spec.ep_axis)
    tokens_per_rank = num_tokens // ep
    shard = ep_shard_idx[:1]
    w = tk_arg.SingleWeightWrapper.create(w1, w1_scale, None, fused_gate_up=True)
    w2_arg = tk_arg.SingleWeightWrapper.create(w2, w2_scale, None)
    # The whole experts of this device's group start at the group's first
    # whole expert, in the order of the group's slices on each member.
    # (Unsigned: signed division's sign fix-up adds scalar XLA ops per call.)
    group = shard
    if split > 1:
        group = (shard.astype(jnp.uint32) // split).astype(jnp.int32)
    group_offset = group * local_experts

    front = None
    if router is not None and fused_front:
        front = _routed_front(
            x,
            a,
            b,
            w,
            w2_arg,
            shard,
            group_offset,
            cfg=cfg,
            router=router,
            tokens_per_rank=tokens_per_rank,
            split=split,
            counts=counts,
            counts_row=counts_row,
        )
    if front is not None:
        rows, rows_spec, records, updated_counts = front
    else:
        x_compact = tk_pack.input_pack(x, cfg.gmm_in_format, plan=cfg.plan.pack_plan)
        if router is None:
            metadata = dispatch_metadata(
                b,
                a,
                shard,
                num_experts=local_experts * ep // split,
                tokens_per_rank=tokens_per_rank,
                split=split,
                counts=counts,
                counts_row=counts_row,
            )
        else:
            metadata = routed_dispatch_metadata(
                a,
                b,
                shard,
                topk=router.topk,
                tokens_per_rank=tokens_per_rank,
                split=split,
                weights_dtype=router.weights_dtype,
                counts=counts,
                counts_row=counts_row,
            )
        group_sizes, scatter, gather, records = metadata[:4]
        updated_counts = metadata[4] if counts is not None else None
        gmm_rows = tk_gmm.routing_gmm(
            x=x_compact,
            w=w,
            w2=w2_arg,
            group_sizes=group_sizes,
            gather=tk_arg.RoutingWrapper.create(gather),
            scatter=tk_arg.RoutingWrapper.create(scatter, remote_axis=cfg.spec.ep_axis),
            fuse_act=cfg.spec.activation,
            out_format=cfg.gmm_out_format,
            group_offset=group_offset,
            custom_plan=cfg.plan.gmm_plan,
        )
        rows, rows_spec = gmm_rows.data, gmm_rows.spec

    def result(out):
        if counts is None:
            return out
        return (
            (*out, updated_counts) if isinstance(out, tuple) else (out, updated_counts)
        )

    reduce_cfg = _output_reduce_config(
        rows_spec, tokens_per_rank, topk * split, cfg.plan.combine_plan
    )
    shape = (tokens_per_rank, x.shape[1])
    if shared:
        return result(
            _routed_and_shared(
                x,
                records,
                rows,
                reduce_cfg,
                shape,
                ep_shard_idx,
                gather_layout,
                shared,
                norm_eps,
                # b: the router's padding mask, a suffix of rows
                valid_rows=None
                if router is None
                else num_tokens - jnp.sum((b != 0).astype(jnp.int32), keepdims=True),
            )
        )
    if gather_layout is not None and staged_tp32.all_gather_fits(
        shape, x.dtype, gather_layout[1], _output_reduce_vmem_bytes(reduce_cfg)
    ):
        table, qs = gather_layout
        row = jnp.asarray(table)[ep_shard_idx[0]]
        out = _output_reduce_all_gather(records, rows, reduce_cfg, row, qs)
        return result(out.reshape(-1, out.shape[2]))
    out = _output_reduce(records, rows, reduce_cfg)
    if gather_layout is not None:
        table, qs = gather_layout
        row = jnp.asarray(table)[ep_shard_idx[0]]
        return result(staged_tp32.all_gather(out, row, qs).reshape(-1, out.shape[1]))
    return result(
        jax.lax.all_gather(
            out,
            axis_name=cfg.spec.reduction_axis,
            axis=0,
            tiled=True,
        )
    )


def routing_moe(
    x: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    ep_shard_idx: jax.Array,
    *,
    mesh,
    activation: str,
    ep_axis,
    plan: tk_plan.RoutingMoEPlan,
    gather_layout=None,
    split: int = 1,
    router: Router | None = None,
    shared: tuple = (),
    norm_eps: float | None = None,
    counts: jax.Array | None = None,
    counts_row: jax.Array | None = None,
    fused_front: bool = True,
):
    """tk_modular.routing_moe for replicated tokens with remote scatter, on
    `_replicated_moe_local`: same spec, plan and sharding. gather_layout,
    split: see `_replicated_moe_local`; with split > 1 the spec is that of
    the slices' picks, as tk_modular.routing_moe gets them. With `router`,
    topk_weights and topk_ids are the router logits [T, E] and the padding
    mask [T] (nonzero: a padded row; with `shared`, a suffix of rows: the
    shared expert's side counts the valid rows from it), and the dispatch
    kernel picks the experts (`_route`). shared:
    the replicated shared expert's (gate, w13, w13_scale, w2), the same on
    every rank (`_replicated_moe_local`); with norm_eps, returns (residual,
    normed rows) of the next layer's input norm (`_shared_expert_side`).
    counts: int32 [R, 128], the same on every rank; returned after the result
    with one added for each expert a token picked in its rows from
    `counts_row` (int32 [1]) on (`dispatch_metadata`).
    fused_front: see `_replicated_moe_local`."""
    topk = topk_ids.shape[1] if router is None else router.topk
    moe_spec = tk_moe_spec.RoutingMoESpec.create(
        x=tk_spec.ActivationSpec(
            row_size=x.shape[0], col_size=x.shape[1], dtype=x.dtype, quant=None
        ),
        topk=topk * split,
        w1=tk_arg.SingleWeightWrapper.create(
            w1, w1_scale, None, fused_gate_up=True
        ).spec,
        w2=tk_arg.SingleWeightWrapper.create(w2, w2_scale, None).spec,
        activation=activation,
        mesh=mesh,
        ep_axis=ep_axis,
        tp_axis=None,
        use_sp=False,
        reduce_output=True,
    )
    cfg = tk_config.RoutingMoEConfig(
        spec=moe_spec,
        plan=tk_plan.ResolvedMoEPlan.create(
            plan,
            spec=moe_spec,
            tpu_info=extended_tpu_info.get_extended_tpu_info(mesh=mesh),
        ),
    )
    if cfg.output_collective != tk_config.OutputCollective.ALL_GATHER:
        raise ValueError(f"unexpected output collective {cfg.output_collective}")
    # The kernel produces no row_group, which only the live-group walk reads.
    if plan.gmm_plan is not None and plan.gmm_plan.live_group_walk:
        raise ValueError("routing_moe_replicated does not support live_group_walk")

    counted = () if counts is None else (counts, _counts_row(counts_row))

    def local(x, a, b, w1, w2, w1_scale, w2_scale, ep_shard_idx, *rest):
        return _replicated_moe_local(
            x,
            a,
            b,
            w1,
            w2,
            w1_scale,
            w2_scale,
            ep_shard_idx,
            cfg=cfg,
            gather_layout=gather_layout,
            split=split,
            router=router,
            shared=rest[: len(shared)],
            norm_eps=norm_eps,
            counts=rest[len(shared)] if counted else None,
            counts_row=rest[len(shared) + 1] if counted else None,
            fused_front=fused_front,
        )

    out_specs = (moe_spec.out_pspec,) if norm_eps is None else (moe_spec.out_pspec,) * 2
    out_specs += (jax.sharding.PartitionSpec(),) * bool(counted)
    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.act_pspec,
            moe_spec.w1_pspec,
            moe_spec.w2_pspec,
            moe_spec.w1_scale_pspec,
            moe_spec.w2_scale_pspec,
            moe_spec.ep_shard_idx_pspec,
            *(jax.sharding.PartitionSpec(),) * (len(shared) + len(counted)),
        ),
        out_specs=out_specs[0] if len(out_specs) == 1 else out_specs,
        check_vma=False,
    )(
        x,
        topk_weights,
        topk_ids,
        w1,
        w2,
        w1_scale,
        w2_scale,
        ep_shard_idx,
        *shared,
        *counted,
    )

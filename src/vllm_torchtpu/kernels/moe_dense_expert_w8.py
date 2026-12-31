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
"""MoE over FP8 experts without a token sort, for chips without an FP8 MXU.

From each token's top-k expert ids and weights, one kernel counts each of
this rank's local experts' routes from live tokens, DMAs each routed
expert's FP8 weights into VMEM once (three buffers, so two experts' copies
run ahead of the one computing), feeds them to the MXU as mixed bf16 x FP8
matmuls with the per-channel scales on the f32 products, and adds the routed
tokens' weighted outputs in f32:

    out[t] = sum over k with ids[t, k] local, live[t]:
             weights[t, k] * y(ids[t, k], x[t])
    y(e, x) = bf16(bf16(act(x @ w1[e] * s1[e])) @ w2[e] * s2[e])

`act` is SiLU-and-mul of the gate and up halves, optionally with the gate
clamped above and up clamped to +-limit. The roundings are the grouped-matmul
path's: f32 products, a bf16 activation and a bf16 expert output.

An expert sees its tokens one of two ways:

- dense: every token goes through it, and the tokens that do not route
  there are selected out. Least overhead; the matmul work grows with the
  token count, so it is the choice for up to 64 tokens.
- gathered: each token's rank among the expert's routes comes from prefix
  counts (matmuls on the 0/1 route matrix), and one-hot bf16 matmuls move
  the expert's tokens into tiles of 128 rows and its outputs back, exactly.
  Moving a tile's outputs back writes every token's row of the f32 sum, so
  it costs the same whatever the tile's height: with taller tiles an expert
  with many routes pays it fewer times. In runs on a v6e-8, at 64 rows a rank
  whose experts were popular spent most of its time there, and the other
  ranks waited for it in the all-reduce; at 256 rows the expert matmuls
  outgrew the weight DMAs they hide behind when the routes were spread
  evenly.

Either way there is no sort, permutation or combine to do and only the
result goes to HBM. `kernels/experimental/moe_dense_expert.py` is the dense
way for chips with an FP8 MXU, which quantizes the activations instead.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

# A VMEM tile's lanes and sublanes: `num_lanes` and `num_sublanes` of every
# chip in `pltpu.get_tpu_info`.
_LANES = 128
_SUBLANES = 8
# Expert weight buffers: two experts' DMAs run ahead of the one computing.
_SLOTS = 3
_DMAS_PER_EXPERT = 4
# Tokens per block of the route-rank prefix counts.
_RANK_BLOCK = 512
# Above this many tokens the gathered way is faster on a v6e, at 1,536-wide
# tokens and experts, 64 experts and 16 routes a token (they tie at 64).
GATHER_ROWS = 64
# Rows of one gathered tile.
GATHER_TILE = 128
# The largest token count the kernel takes, and the largest its TPU test runs.
# The tokens, gathered tokens and f32 sum stay in VMEM (26 MiB at 2048 tokens
# of 1536). Their bytes don't give the bound: on a v6e the VMEM operands and
# scratch buffers fit the kernel's limit at twice the tokens, a count no test
# runs, and the body's temporaries aren't counted.
MAX_TOKENS = 2048
# Contract the first dims: the one-hot's transpose times the tokens.
_TN = (((0,), (0,)), ((), ()))
# The kernel's VMEM limit, and the share of the chip's VMEM its explicit
# buffers leave for the body's temporaries (the f32 products and route
# masks), as fractions of the chip's VMEM.
_VMEM_LIMIT = 3 / 4
_TEMPORARIES = 1 / 8


def vmem_bytes(tokens: int, hidden: int, inter: int, experts: int, gather: bool) -> int:
    """The kernel's VMEM operands and scratch buffers, in bytes: three
    experts' FP8 weights and their scales, the route weights, counts and
    ranks, the gathered tokens, one expert's activations, the f32 sum, and
    the tokens, output, ids, weights and live flags (each a lane-padded
    column)."""
    padded = pl.cdiv(experts, _LANES) * _LANES
    rows = tokens if gather else _SUBLANES
    weights = _SLOTS * (3 * hidden * inter + _SUBLANES * (2 * inter + hidden) * 4)
    routes = (tokens + _SUBLANES + rows) * padded * 4
    work = rows * hidden * 2 + (GATHER_TILE if gather else tokens) * inter * 2
    io = tokens * (hidden * 2 * 2 + hidden * 4 + 3 * _LANES * 4)
    return weights + routes + work + io


def fits_vmem(
    tokens: int, hidden: int, inter: int, experts: int, gather: bool, vmem: int
) -> bool:
    """Whether the buffers (`vmem_bytes`) leave `_TEMPORARIES` of a chip's
    `vmem` bytes free within the kernel's limit."""
    free = vmem * (_VMEM_LIMIT - _TEMPORARIES)
    return vmem_bytes(tokens, hidden, inter, experts, gather) <= free


def _block_cols(*dims: int) -> int:
    """The widest of 512, 256 and 128 columns that divides every dim."""
    for cols in (512, 256, _LANES):
        if all(d % cols == 0 for d in dims):
            return cols
    raise NotImplementedError(f"MoE dims {dims} must be multiples of {_LANES}")


def _act(gate: jax.Array, up: jax.Array, limit: float | None) -> jax.Array:
    if limit is not None:
        gate = jnp.minimum(gate, limit)
        up = jnp.clip(up, -limit, limit)
    return jax.nn.silu(gate) * up


def _kernel(
    start_s,
    x_ref,
    ids_ref,
    w_ref,
    live_ref,
    w1_hbm,
    w2_hbm,
    s1_hbm,
    s2_hbm,
    out_ref,
    w1_buf,
    w2_buf,
    s1_buf,
    s2_buf,
    coeff_ref,
    counts_v,
    counts_s,
    ranks_ref,
    xz_ref,
    a_ref,
    acc_ref,
    order_ref,
    sem,
    count_sem,
    *,
    tokens,
    topk,
    hidden,
    inter,
    experts,
    cols,
    limit,
    tile,
):
    start = start_s[0]

    # coeff[t, e]: token t's routing weight on local expert e; routed[t, e]
    # whether t routes there (a token picks an expert at most once).
    local_ids = ids_ref[...] - start
    live = live_ref[...] != 0
    weights = jnp.where(live, w_ref[...], 0.0)
    column = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
    coeff = jnp.zeros(coeff_ref.shape, jnp.float32)
    routed = jnp.zeros(coeff_ref.shape, jnp.float32)
    for j in range(topk):
        hit = live & (column == local_ids[:, j : j + 1])
        coeff += jnp.where(hit, weights[:, j : j + 1], 0)
        routed += hit.astype(jnp.float32)
    coeff_ref[...] = coeff
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    # Each local expert's route count, to SMEM for the scalar loops.
    counts = jnp.sum(routed, axis=0, keepdims=True).astype(jnp.int32)
    counts_v[...] = jnp.broadcast_to(counts, counts_v.shape)
    copy = pltpu.make_async_copy(counts_v.at[pl.ds(0, 1)], counts_s, count_sem)
    copy.start()
    if tile is not None:
        # ranks[t, e]: how many earlier tokens route to e, or -1 if t does
        # not; prefix counts by matmuls on the 0/1 routes (exact in f32), in
        # blocks of tokens.
        routed_b = routed.astype(jnp.bfloat16)
        carry = jnp.zeros((1, coeff_ref.shape[1]), jnp.float32)
        for lo in range(0, tokens, _RANK_BLOCK):
            size = min(_RANK_BLOCK, tokens - lo)
            row = lax.broadcasted_iota(jnp.int32, (size, size), 0)
            col = lax.broadcasted_iota(jnp.int32, (size, size), 1)
            block = routed_b[lo : lo + size]
            ranks = jnp.dot(
                (col < row).astype(jnp.bfloat16),
                block,
                preferred_element_type=jnp.float32,
            )
            ranks_ref[lo : lo + size] = jnp.where(block != 0, ranks + carry, -1.0)
            carry += jnp.sum(routed[lo : lo + size], axis=0, keepdims=True)
        # The one-hot gather multiplies every row, so padding rows (which hold
        # anything, NaN included) and non-finite values of live rows must be
        # zeros: 0 * NaN would reach every gathered row.
        x = x_ref[...]
        # Mosaic tests finiteness on f32 values only.
        finite = jnp.isfinite(x.astype(jnp.float32))
        xz_ref[...] = jnp.where(live & finite, x, 0).astype(xz_ref.dtype)
    copy.wait()

    def compact(e, count):
        @pl.when(counts_s[0, e] != 0)
        def _():
            order_ref[count] = e

        return count + (counts_s[0, e] != 0).astype(jnp.int32)

    count = lax.fori_loop(0, experts, compact, jnp.int32(0))

    def copies(step):
        e = order_ref[step]
        slot = lax.rem(step, _SLOTS)
        return [
            pltpu.make_async_copy(w1_hbm.at[e], w1_buf.at[slot], sem.at[slot, 0]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_buf.at[slot], sem.at[slot, 1]),
            pltpu.make_async_copy(s1_hbm.at[e, 0], s1_buf.at[slot], sem.at[slot, 2]),
            pltpu.make_async_copy(s2_hbm.at[e, 0], s2_buf.at[slot], sem.at[slot, 3]),
        ]

    def expert(xs, w1, w2, s1, s2):
        """The expert's output for rows `xs`, as bf16 blocks of `cols`
        columns."""
        for n in range(0, inter, cols):
            gate = jnp.dot(xs, w1[:, n : n + cols], preferred_element_type=jnp.float32)
            up = jnp.dot(
                xs,
                w1[:, inter + n : inter + n + cols],
                preferred_element_type=jnp.float32,
            )
            gate = gate * s1[:, n : n + cols]
            up = up * s1[:, inter + n : inter + n + cols]
            a_ref[:, n : n + cols] = _act(gate, up, limit).astype(jnp.bfloat16)
        a = a_ref[...]
        for n in range(0, hidden, cols):
            y = jnp.dot(a, w2[:, n : n + cols], preferred_element_type=jnp.float32)
            yield n, (y * s2[:, n : n + cols]).astype(jnp.bfloat16)

    def compute(step):
        e = order_ref[step]
        slot = lax.rem(step, _SLOTS)
        w = (w1_buf.at[slot], w2_buf.at[slot], s1_buf.at[slot], s2_buf.at[slot])
        c = jnp.sum(jnp.where(column == e, coeff_ref[...], 0), axis=1, keepdims=True)
        if tile is None:
            for n, y in expert(x_ref[...], *w):
                # A token that does not route here may have a non-finite
                # output (padding rows hold anything): select, not multiply.
                acc_ref[:, n : n + cols] += jnp.where(
                    c != 0, y.astype(jnp.float32) * c, 0
                )
            return
        rank = jnp.sum(jnp.where(column == e, ranks_ref[...], 0), axis=1, keepdims=True)
        lane = lax.broadcasted_iota(jnp.int32, (1, tile), 1).astype(jnp.float32)

        def rows(j, carry):
            first = (j * tile).astype(jnp.float32)
            # onehot[t, r]: token t is the expert's row first + r. One-hot
            # bf16 matmuls move the rows exactly, in and back out.
            onehot = (rank == lane + first).astype(jnp.bfloat16)
            xs = lax.dot_general(
                onehot, xz_ref[...], _TN, preferred_element_type=jnp.float32
            )
            for n, y in expert(xs.astype(jnp.bfloat16), *w):
                placed = jnp.dot(onehot, y, preferred_element_type=jnp.float32)
                acc_ref[:, n : n + cols] += jnp.where(c != 0, placed * c, 0)
            return carry

        lax.fori_loop(0, pl.cdiv(counts_s[0, e], tile), rows, 0)

    @pl.when(count > 0)
    def _():
        for first in range(_SLOTS - 1):

            @pl.when(first < count)
            def _(first=first):
                for copy in copies(jnp.int32(first)):
                    copy.start()

        def body(step, carry):
            for copy in copies(step):
                copy.wait()

            @pl.when(step + _SLOTS - 1 < count)
            def _():
                for copy in copies(step + _SLOTS - 1):
                    copy.start()

            compute(step)
            return carry

        lax.fori_loop(0, count, body, 0)

    out_ref[...] = acc_ref[...].astype(out_ref.dtype)


def _cost_estimate(
    small: list[jax.Array],
    weights: list[jax.Array],
    out: jax.ShapeDtypeStruct,
    *,
    topk: int,
    global_experts: int,
    tile: int | None,
) -> pl.CostEstimate:
    """The expected cost when the tokens route evenly: each of `T` tokens
    picks each local expert with chance `K / N`, so `E * (1 - (1 - K / N)**T)`
    experts are routed to and DMA'd in. Each takes every token the dense way;
    the gathered way, tiles of its routes and the one-hot matmuls that move
    them in and out."""
    tokens, hidden = out.shape
    experts, inter, _ = weights[1].shape
    active = experts * (1 - (1 - topk / global_experts) ** tokens)
    if tile is None:
        rows, moves = active * tokens, 0.0
    else:
        routes = tokens * topk * experts / global_experts
        rows = max(active, routes / tile) * tile
        moves = 4 * tokens * hidden * rows
    return estimate(
        flops=6 * rows * hidden * inter + moves,
        transcendentals=rows * inter,  # SiLU's exp
        bytes_accessed=active * nbytes(*weights) / experts + nbytes(*small, out),
    )


@functools.partial(
    jax.jit,
    static_argnames=("swiglu_limit", "gather", "global_experts", "interpret"),
)
def dense_expert_moe_w8(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    live: jax.Array,
    experts_start: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    *,
    swiglu_limit: float | None = None,
    gather: bool | None = None,
    global_experts: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """This rank's routed-expert sum `[T, H]` bf16, before any all-reduce.

    Args:
      x: `[T, H]` bf16 tokens, `T` a multiple of 8 up to `MAX_TOKENS`.
      topk_ids: `[T, K]` int32 global expert ids.
      topk_weights: `[T, K]` f32 routing weights.
      live: `[T]` int32, 0 for a padding token (it routes nowhere).
      experts_start: `[1]` int32, the first global id of this rank's experts.
      w1: `[E, H, 2I]` FP8, the gate then the up projection, input-major.
      w2: `[E, I, H]` FP8.
      s1: `[E, 1, 1, 2I]` f32 per-output-channel scales of `w1`.
      s2: `[E, 1, 1, H]` f32 per-output-channel scales of `w2`.
      swiglu_limit: clamp the gate above and up to +-limit, or None.
      gather: the gathered way rather than the dense one; None picks it above
        `GATHER_ROWS` tokens. Production passes None; tests set it to run
        both ways at one small shape.
      global_experts: the model's routed expert count `N`, for the cost
        estimate's expected routed experts; None if `E` are all of them.
    """
    tokens, hidden = x.shape
    topk = topk_ids.shape[1]
    experts, inter, _ = w2.shape
    if tokens % _SUBLANES or tokens > MAX_TOKENS:
        raise NotImplementedError(
            f"token count {tokens} is not a multiple of {_SUBLANES} up to {MAX_TOKENS}"
        )
    if w1.shape != (experts, hidden, 2 * inter) or w2.shape[2] != hidden:
        raise NotImplementedError(
            f"expert weights {w1.shape} and {w2.shape} do not match {x.shape}"
        )
    if s1.shape != (experts, 1, 1, 2 * inter) or s2.shape != (experts, 1, 1, hidden):
        raise NotImplementedError(
            f"scales {s1.shape} and {s2.shape} are not per output channel"
        )
    assert x.dtype == jnp.bfloat16, x.dtype
    assert topk_ids.shape == topk_weights.shape == (tokens, topk)
    assert live.shape == (tokens,) and experts_start.shape == (1,)
    cols = _block_cols(hidden, inter)
    if gather is None:
        gather = tokens > GATHER_ROWS
    tile = GATHER_TILE if gather else None
    padded_experts = pl.cdiv(experts, _LANES) * _LANES

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(
        _kernel,
        tokens=tokens,
        topk=topk,
        hidden=hidden,
        inter=inter,
        experts=experts,
        cols=cols,
        limit=swiglu_limit,
        tile=tile,
    )
    vmem_limit = None
    if not interpret:
        capacity = pltpu.get_tpu_info().vmem_capacity_bytes
        gathered = tile is not None
        if not fits_vmem(tokens, hidden, inter, experts, gathered, capacity):
            need = vmem_bytes(tokens, hidden, inter, experts, gathered)
            raise NotImplementedError(
                f"dense_expert_moe_w8's buffers for {tokens} tokens of {hidden}, "
                f"{experts} experts of {inter} take {need / 2**20:.1f} MiB, more "
                f"than {_VMEM_LIMIT - _TEMPORARIES:.3f} of the chip's "
                f"{capacity / 2**20:.0f} MiB"
            )
        vmem_limit = int(capacity * _VMEM_LIMIT)
    small = [experts_start, x, topk_ids, topk_weights.astype(jnp.float32)]
    small.append(live.reshape(tokens, 1))
    weights = [w1, w2, s1.astype(jnp.float32), s2.astype(jnp.float32)]
    out_shape = jax.ShapeDtypeStruct((tokens, hidden), x.dtype)
    cost = _cost_estimate(
        small,
        weights,
        out_shape,
        topk=topk,
        global_experts=global_experts or experts,
        tile=tile,
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        cost_estimate=cost,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[vmem] * 4 + [hbm] * 4,
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((_SLOTS, hidden, 2 * inter), w1.dtype),
                pltpu.VMEM((_SLOTS, inter, hidden), w2.dtype),
                pltpu.VMEM((_SLOTS, 1, 2 * inter), jnp.float32),
                pltpu.VMEM((_SLOTS, 1, hidden), jnp.float32),
                pltpu.VMEM((tokens, padded_experts), jnp.float32),
                pltpu.VMEM((_SUBLANES, padded_experts), jnp.int32),
                pltpu.SMEM((1, padded_experts), jnp.int32),
                pltpu.VMEM(
                    (tokens if tile else _SUBLANES, padded_experts), jnp.float32
                ),
                pltpu.VMEM((tokens if tile else _SUBLANES, hidden), jnp.bfloat16),
                pltpu.VMEM((tile or tokens, inter), jnp.bfloat16),
                pltpu.VMEM((tokens, hidden), jnp.float32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((_SLOTS, _DMAS_PER_EXPERT)),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"dense_expert_moe_w8_t{tokens}_e{experts}",
    )(*small, *weights)

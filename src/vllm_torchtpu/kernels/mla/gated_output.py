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
"""A gated MLA layer's output in one TensorCore kernel, up to the TP
all-reduce:

    v   = attn[:, h] @ W_UV[h]              per head
    y   = v * sigmoid(x @ W_gate.T)         in f32
    out = y @ W_o.T                         this chip's partial sum

with `v`, the gate projection, `y` and `out` each rounded to bf16, as
vLLM's TPU path does.

The weights are whole VMEM operands in vLLM's `[out, in]` layout: in xprof
traces on a v6e, XLA prefetched them while the attention kernels ran. In the
`[T, H, L]` attention output each 32-bit sublane holds a pair of heads (the
low half head `2p`, the high half head `2p + 1`). The kernel reads a pair as
bf16 rows interleaved by head, multiplies them by both heads' `W_UV` and
keeps each head's rows: the bf16 rounding of `v` then packs the pair back
into 32-bit words, from which each head's `v` is exact in f32. This costs a
second `W_UV` matmul per pair but no conversion of the inputs.

For decode-sized steps, `mla_gated_output_all_reduce_shard` runs the TP
all-reduce in the same kernel (`all_reduce.produce_all_reduce_shard`): the
two-shot's barrier overlaps the output's computation, and the output goes
to the other chips straight from VMEM. For longer steps,
`mla_gated_output_reduce_scatter_shard` runs the ring reduce-scatter of
sequence parallelism in the kernel, computing each ring step's rows while
the previous step's sums cross the links.

Each entry point admits a shape only when its VMEM operands, buffers and
f32 products fit its VMEM limit, and raises NotImplementedError otherwise.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import all_reduce
from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]
# A tile's sublanes: `num_sublanes` of every chip in `pltpu.get_tpu_info`.
_SUBLANES = 8
# Rows `mla_gated_output_reduce_scatter_shard` computes together by default:
# two ring steps' rows at 1,024 tokens on 8 devices. One step's 128 rows make
# matmul blocks too short for the MXU.
_PRODUCTION_ROWS = 256


def _dot_nt(x: jax.Array, w: jax.Array) -> jax.Array:
    return lax.dot_general(x, w, _NT, preferred_element_type=jnp.float32)


def _kernel(
    attn_ref,  # [bt, H, L] bf16
    x_ref,  # [bt, D] bf16
    w_uv,  # [H, L, V]
    w_gate,  # [H * V, D]
    w_o,  # [D, H * V]
    out_ref,  # [bt, D]
    y_buf,  # [bt, H * V] bf16
):
    _gated_values(attn_ref, x_ref, w_uv, w_gate, y_buf)
    _project(y_buf, w_o, out_ref)


def _gated_values(attn_ref, x_ref, w_uv, w_gate, y_buf, *, interpret=False):
    """`y = v * sigmoid(x @ W_gate.T)` of a token block into `y_buf`."""
    heads, _, v_dim = w_uv.shape
    gate = _dot_nt(x_ref[...], w_gate[...]).astype(jnp.bfloat16)
    if interpret:
        # The interpreter can't index a bitcast ref. A bitcast of the loaded
        # block packs the same head pairs into each word.
        attn_words = pltpu.bitcast(attn_ref[...], jnp.uint32)
    else:
        attn_words = attn_ref.bitcast(jnp.uint32)  # [bt, H / 2, L]
    for pair in range(heads // 2):
        # Row 2t is token t's head 2p, row 2t + 1 its head 2p + 1.
        rows = pltpu.bitcast(attn_words[:, pair, :], jnp.bfloat16)
        v_even = jnp.dot(rows, w_uv[2 * pair], preferred_element_type=jnp.float32)
        v_odd = jnp.dot(rows, w_uv[2 * pair + 1], preferred_element_type=jnp.float32)
        odd_row = lax.broadcasted_iota(jnp.int32, v_even.shape, 0) % 2 == 1
        v = jnp.where(odd_row, v_odd, v_even).astype(jnp.bfloat16)
        v_words = pltpu.bitcast(v, jnp.uint32)  # [bt, V]
        for h, v_h in (
            (2 * pair, v_words << 16),
            (2 * pair + 1, v_words & jnp.uint32(0xFFFF0000)),
        ):
            cols = slice(h * v_dim, (h + 1) * v_dim)
            g = jax.nn.sigmoid(gate[:, cols].astype(jnp.float32))
            y_buf[:, cols] = (pltpu.bitcast(v_h, jnp.float32) * g).astype(jnp.bfloat16)


def _project(y_buf, w_o, out_ref):
    """`y @ W_o.T` of a token block."""
    out_ref[...] = _dot_nt(y_buf[...], w_o[...]).astype(jnp.bfloat16)


def _token_bytes(heads: int, latent: int, hidden: int, v_dim: int) -> tuple[int, int]:
    """VMEM per token: (the attention output and hidden states in, the
    output out), and (the gated values in bf16 with the gate and output
    projections' f32 products)."""
    io = (heads * latent + 2 * hidden) * 2
    work = heads * v_dim * 2 + (heads * v_dim + hidden) * 4
    return io, work


def output_block(
    num_tokens: int,
    heads: int,
    latent: int,
    hidden: int,
    v_dim: int,
    *,
    block_tokens: int,
    vmem_capacity: int,
) -> int | None:
    """Tokens per grid step of `mla_gated_output`: `block_tokens`, halved
    while the weights, the double-buffered blocks and their work buffers
    don't fit its VMEM limit (3/8 of `vmem_capacity`); None if 8 don't."""
    weights = (heads * latent * v_dim + 2 * heads * v_dim * hidden) * 2
    io, work = _token_bytes(heads, latent, hidden, v_dim)
    block = min(block_tokens, num_tokens)
    while weights + block * (2 * io + work) > vmem_capacity * 3 // 8:
        if block <= _SUBLANES:
            return None
        block = max(_SUBLANES, block // 2 // _SUBLANES * _SUBLANES)
    return block


def _check(attn, x, w_uv, w_gate, w_o) -> None:
    num_tokens, heads, latent = attn.shape
    hidden = x.shape[1]
    v_dim = w_uv.shape[2]
    weights = (w_uv, w_gate, w_o)
    for a in (attn, x) + weights:
        assert a.dtype == jnp.bfloat16, f"mla_gated_output takes bf16, got {a.dtype}"
    assert heads % 2 == 0, f"mla_gated_output reads heads in pairs, got {heads}"
    assert x.shape == (num_tokens, hidden), x.shape
    assert w_uv.shape[:2] == (heads, latent), w_uv.shape
    assert w_gate.shape == (heads * v_dim, hidden), w_gate.shape
    assert w_o.shape == (hidden, heads * v_dim), w_o.shape
    if num_tokens % _SUBLANES:
        # A block's pair rows become `2 * block` bf16 rows: whole sublane tiles
        # only.
        raise NotImplementedError(
            f"mla_gated_output takes a multiple of {_SUBLANES} tokens, got {num_tokens}"
        )
    vmem_capacity = all_reduce.chip_vmem_bytes()
    weight_bytes = sum(w.size * w.dtype.itemsize for w in weights)
    if weight_bytes > vmem_capacity // 4:
        raise NotImplementedError(
            f"mla_gated_output keeps its weights in VMEM: {weight_bytes / 2**20:.1f} "
            f"MiB of weights exceed a quarter of the chip's "
            f"{vmem_capacity / 2**20:.0f} MiB; shard the heads over more chips"
        )


def _cost(attn, x, weights, out=None) -> pl.CostEstimate:
    _, heads, latent = attn.shape
    values = attn.shape[0] * heads * weights[0].shape[2]
    hidden = x.shape[1]
    # W_UV twice per head pair, the gate and output projections; a sigmoid
    # and a multiply per value.
    return estimate(
        flops=4 * values * latent + 4 * values * hidden + values,
        transcendentals=values,
        bytes_accessed=nbytes(attn, x, *weights, out),
    )


@functools.partial(jax.jit, static_argnames=("block_tokens",))
def mla_gated_output(
    attn: jax.Array,
    x: jax.Array,
    w_uv: jax.Array,
    w_gate: jax.Array,
    w_o: jax.Array,
    *,
    block_tokens: int = 256,
) -> jax.Array:
    """This chip's share of a gated MLA layer's output.

    Args:
        attn: `[T, H, L]` bf16 latent attention output of this chip's heads.
        x: `[T, D]` bf16 hidden states the gate projects.
        w_uv: `[H, L, V]` bf16 value up-projection.
        w_gate: `[H * V, D]` bf16 gate projection (this chip's heads).
        w_o: `[D, H * V]` bf16 output projection (this chip's heads).
        block_tokens: tokens per grid step, a multiple of 8; halved until
            the blocks fit the VMEM limit (`output_block`).

    Returns:
        `[T, D]` bf16, before the all-reduce over the heads' chips.
    """
    assert block_tokens % _SUBLANES == 0, block_tokens
    weights = (w_uv, w_gate, w_o)
    _check(attn, x, *weights)
    num_tokens, heads, latent = attn.shape
    hidden = x.shape[1]
    v_dim = w_uv.shape[2]
    vmem_capacity = all_reduce.chip_vmem_bytes()
    block = output_block(
        num_tokens,
        heads,
        latent,
        hidden,
        v_dim,
        block_tokens=block_tokens,
        vmem_capacity=vmem_capacity,
    )
    if block is None:
        raise NotImplementedError(
            f"mla_gated_output: 8 tokens of {heads} heads don't fit next to the "
            f"weights in 3/8 of the chip's {vmem_capacity / 2**20:.0f} MiB"
        )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16)
    cost = _cost(attn, x, weights, out_shape)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[
            pl.BlockSpec((block, heads, latent), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, hidden), lambda i: (i, 0)),
        ]
        + [vmem] * len(weights),
        out_specs=pl.BlockSpec((block, hidden), lambda i: (i, 0)),
        out_shape=out_shape,
        cost_estimate=cost,
        scratch_shapes=[pltpu.VMEM((block, heads * v_dim), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # The weights (up to a quarter of VMEM) and the token blocks; the
            # rest stays free for the next ops' operands, which XLA
            # prefetched in xprof traces on a v6e.
            vmem_limit_bytes=vmem_capacity * 3 // 8,
        ),
        name="mla_gated_output",
    )(attn, x, *weights)


def _ring_group(n: int, group: int, fits: Callable[[int], bool]) -> int:
    """The largest divisor of the ring's `n` devices, at most `group`, whose
    ring steps' rows `fits`; 1 when none does."""
    g = min(group, n)
    while g > 1 and (n % g or not fits(g)):
        g -= 1
    return g


def mla_gated_output_reduce_scatter_shard(
    attn: jax.Array,
    x: jax.Array,
    w_uv: jax.Array,
    w_gate: jax.Array,
    w_o: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    ring: tuple[int, ...],
    collective_id: int,
    group: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: this device's `[T / n, D]` rows of `mla_gated_output`
    of every device's heads summed by the ring reduce-scatter
    (`all_reduce.reduce_scatter_ring_shard`), in one kernel that computes
    the output two row blocks at a time in the order the ring adds them
    (`all_reduce.produce_reduce_scatter_ring_shard`). The attention output
    and the hidden states stay in HBM and each step's rows load while the
    step before computes. `group` ring steps' blocks compute together
    (`all_reduce.produce_reduce_scatter_ring_shard`), by default as many as
    make about `_PRODUCTION_ROWS` rows, fewer while they don't fit half the
    VMEM. Needs `all_reduce.ring_rows_layout(T, D, n)`; `interpret` runs
    the Pallas interpreter (CPU tests on 8 host devices).
    """
    weights = (w_uv, w_gate, w_o)
    _check(attn, x, *weights)
    num_tokens, heads, latent = attn.shape
    hidden = x.shape[1]
    n = num_devices
    if all_reduce.ring_rows_layout(num_tokens, hidden, n) is None:
        raise ValueError(f"the ring cannot split {num_tokens} rows {2 * n} ways")
    block = num_tokens // (2 * n)
    if group is None:
        group = max(1, _PRODUCTION_ROWS // (2 * block))
    elif group < 1 or n % group:
        raise ValueError(f"group must divide the ring's {n} devices, got {group}")
    vmem_capacity = all_reduce.chip_vmem_bytes()
    _, work = _token_bytes(heads, latent, hidden, w_uv.shape[2])
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16)

    def scratch(rows: int) -> list[Any]:
        return [
            pltpu.VMEM((rows, heads, latent), jnp.bfloat16),
            pltpu.VMEM((rows, heads, latent), jnp.bfloat16),
            pltpu.VMEM((rows, hidden), jnp.bfloat16),
            pltpu.VMEM((rows, hidden), jnp.bfloat16),
            pltpu.VMEM((rows, heads * w_uv.shape[2]), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, 2, rows // block)),
        ]

    def need(group: int) -> int:
        rows = 2 * group * block
        buffers = all_reduce.produce_scatter_vmem_bytes(
            (attn, x, *weights),
            (hbm, hbm, vmem, vmem, vmem),
            out,
            n,
            group,
            scratch(rows),
        )
        # The gate and output projections' f32 products of one production.
        return buffers + rows * (work - heads * w_uv.shape[2] * 2)

    # Fewer ring steps' rows at a time while they don't fit half the VMEM.
    group = _ring_group(n, group, lambda g: need(g) <= vmem_capacity // 2)
    if need(group) > vmem_capacity // 2:
        raise NotImplementedError(
            f"mla_gated_output_reduce_scatter_shard: {num_tokens} tokens of "
            f"{heads} heads need {need(group) / 2**20:.1f} MiB of VMEM, over "
            f"half the chip's {vmem_capacity / 2**20:.0f} MiB"
        )
    rows = 2 * group * block

    def copies(attn_hbm, x_hbm, starts, slot, attn_bufs, x_bufs, sems):
        for i, start in enumerate(starts):
            src = pl.ds(pl.multiple_of(start, _SUBLANES), block)
            dst = pl.ds(i * block, block)
            yield pltpu.make_async_copy(
                attn_hbm.at[src], attn_bufs[slot].at[dst], sems.at[slot, 0, i]
            )
            yield pltpu.make_async_copy(
                x_hbm.at[src], x_bufs[slot].at[dst], sems.at[slot, 1, i]
            )

    def load(
        attn_hbm, x_hbm, w_uv, w_gate, w_o, a0, a1, x0, x1, y_buf, sems, *, starts, slot
    ):
        for copy in copies(attn_hbm, x_hbm, starts, slot, (a0, a1), (x0, x1), sems):
            copy.start()

    def prepare(
        attn_hbm, x_hbm, w_uv, w_gate, w_o, a0, a1, x0, x1, y_buf, sems, *, starts, slot
    ):
        for copy in copies(attn_hbm, x_hbm, starts, slot, (a0, a1), (x0, x1), sems):
            copy.wait()
        _gated_values(
            (a0, a1)[slot], (x0, x1)[slot], w_uv, w_gate, y_buf, interpret=interpret
        )

    def finish(
        attn_hbm, x_hbm, w_uv, w_gate, w_o, a0, a1, x0, x1, y_buf, sems, *, slot, out
    ):
        _project(y_buf, w_o, out)

    limit = None if interpret else vmem_capacity // 2
    return all_reduce.produce_reduce_scatter_ring_shard(
        load,
        prepare,
        finish,
        (attn, x, *weights),
        (hbm, hbm, vmem, vmem, vmem),
        out,
        axis_name=axis_name,
        num_devices=n,
        ring=ring,
        collective_id=collective_id,
        cost_estimate=_cost(attn, x, weights),
        name="mla_gated_output_ring_scatter",
        group=group,
        scratch_shapes=scratch(rows),
        vmem_limit_bytes=limit,
        interpret=interpret,
    )


def mla_gated_output_all_reduce_shard(
    attn: jax.Array,
    x: jax.Array,
    w_uv: jax.Array,
    w_gate: jax.Array,
    w_o: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    collective_id: int,
) -> jax.Array:
    """Inside `shard_map`: `mla_gated_output` of this chip's heads summed
    over the `num_devices` of the mesh axis `axis_name` by the two-shot, in
    one kernel with all the tokens in one block. Needs a `two_shot_split` of
    the `[T, D]` output; `collective_id` as in `all_reduce.all_reduce_shard`.
    """
    weights = (w_uv, w_gate, w_o)
    _check(attn, x, *weights)
    num_tokens, heads, latent = attn.shape
    hidden = x.shape[1]
    out = jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16)
    vmem_capacity = all_reduce.chip_vmem_bytes()
    io, work = _token_bytes(heads, latent, hidden, w_uv.shape[2])
    # The weights, the tokens' inputs and output and their work buffers, and
    # the two-shot's receive buffers (the output's size) and sum (1/n of it).
    need = (
        nbytes(*weights)
        + num_tokens * (io + work)
        + nbytes(out) * (num_devices + 1) // num_devices
    )
    if need > vmem_capacity * 3 // 8:
        raise NotImplementedError(
            f"mla_gated_output_all_reduce_shard: {num_tokens} tokens of {heads} "
            f"heads need {need / 2**20:.1f} MiB of VMEM, over 3/8 of the chip's "
            f"{vmem_capacity / 2**20:.0f} MiB"
        )
    return all_reduce.produce_all_reduce_shard(
        _kernel,
        (attn, x, *weights),
        out,
        axis_name=axis_name,
        num_devices=num_devices,
        collective_id=collective_id,
        cost_estimate=_cost(attn, x, weights),
        name="mla_gated_output_all_reduce_twoshot",
        scratch_shapes=[pltpu.VMEM((num_tokens, heads * w_uv.shape[2]), jnp.bfloat16)],
        vmem_limit_bytes=vmem_capacity * 3 // 8,
    )

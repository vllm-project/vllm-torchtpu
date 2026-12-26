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
"""MLA value up-projection fused with o_proj's per-row fp8 activation quant.

The attention output is `[T, H, kv_lora_rank]` token-major. As XLA ops, the
head-batched `bmm(., W_UV)` relays it out head-major, writes `[H, T, V]` bf16
rows to HBM, and o_proj's quant reads them back to write fp8 rows and scales.
`fused_project_uv_quant` reads the attention output in its own layout, keeps
the bf16 rows in VMEM and writes only the fp8 rows and their scales.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.util import (
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

HEAD_BLOCK = 8
LANE_ALIGN = 128

# fused_project_uv_quant: tokens per grid step (the larger where the bucket
# divides it). Each step pushes all of W_UV through the MXU once, so the larger
# block amortizes it over more rows: 186.8 -> 172.6 us at 4096 tokens x 64
# heads x 512 x 256 on tpu7x with 256 instead of 128.
UV_QUANT_TOKEN_BLOCK = 128
UV_QUANT_TOKEN_BLOCK_LARGE = 256
# The [T, H, C] input comes in by hand, UV_QUANT_HEAD_GROUP heads of a token
# block at a time, through UV_QUANT_SLOTS buffers, two slices ahead: an
# auto-pipelined [256, 64, 512] block, double-buffered, does not fit VMEM beside
# W_UV. Two buffers leave the next slice's DMA exposed.
UV_QUANT_HEAD_GROUP = 16
UV_QUANT_SLOTS = 3


def _uv_quant_blocks(
    tokens: int, heads: int, fits=lambda block_t, group: True
) -> tuple[int, int]:
    """(token block, heads per input slice): the large block where the bucket
    divides it and ``fits(block_t, group)`` holds, else the small one."""
    group = UV_QUANT_HEAD_GROUP if heads % UV_QUANT_HEAD_GROUP == 0 else heads
    if tokens % UV_QUANT_TOKEN_BLOCK_LARGE == 0 and fits(
        UV_QUANT_TOKEN_BLOCK_LARGE, group
    ):
        return UV_QUANT_TOKEN_BLOCK_LARGE, group
    return UV_QUANT_TOKEN_BLOCK, group


def _uv_quant_vmem_bytes(
    block_t: int,
    group: int,
    heads: int,
    latent_dim: int,
    v_head_dim: int,
    itemsize: int,
) -> int:
    """The input slice ring, single-buffered W_UV, one block of bf16 rows and
    the double-buffered fp8 rows and (lane-padded f32) scales, plus the carried
    scales."""
    width = heads * v_head_dim
    return (
        UV_QUANT_SLOTS * block_t * group * latent_dim * itemsize
        + heads * latent_dim * v_head_dim * itemsize
        + block_t * width * itemsize
        + 2 * block_t * (width + LANE_ALIGN * 4)
        + block_t * LANE_ALIGN * 4
    )


def _uv_quant_plan(
    tokens: int, heads: int, latent_dim: int, v_head_dim: int, itemsize: int = 2
) -> tuple[int, int] | None:
    """``fused_project_uv_quant``'s (token block, heads per input slice) for
    this shape, or None when it does not take it: a 16-bit input (read as
    head pairs of 32-bit words), whole token blocks, whole 8-head sublane
    groups, lane-aligned latent and value widths, and buffers that fit VMEM."""
    if (
        itemsize != 2
        or tokens < UV_QUANT_TOKEN_BLOCK
        or tokens % UV_QUANT_TOKEN_BLOCK
        or heads % HEAD_BLOCK
        or latent_dim % LANE_ALIGN
        or v_head_dim % LANE_ALIGN
    ):
        return None
    vmem = _uv_quant_vmem_limit()

    def fits(block_t: int, group: int) -> bool:
        need = _uv_quant_vmem_bytes(
            block_t, group, heads, latent_dim, v_head_dim, itemsize
        )
        return need <= vmem

    block_t, group = _uv_quant_blocks(tokens, heads, fits)
    return (block_t, group) if fits(block_t, group) else None


def _uv_quant_vmem_limit() -> int:
    return pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8


def can_use_fused_project_uv_quant(
    tokens: int, heads: int, latent_dim: int, v_head_dim: int, itemsize: int = 2
) -> bool:
    """Whether ``fused_project_uv_quant`` serves ``[tokens, heads, latent_dim]``
    of ``itemsize``-byte elements x ``[heads, latent_dim, v_head_dim]``
    (``_uv_quant_plan``)."""
    return _uv_quant_plan(tokens, heads, latent_dim, v_head_dim, itemsize) is not None


def _uv_quant_kernel(
    p_hbm,
    w_ref,
    q_ref,
    s_ref,
    p_buf,
    sems,
    y_buf,
    scale_buf,
    *,
    blocks,
    block_t,
    group,
    q_max,
):
    """Grid step t projects token block t (t < blocks) into its bf16 rows and
    quantizes block t - 1's rows (t > 0), one head of each at a time, so the
    quant's vector work fills the MXU's gaps. Both blocks share ``y_buf``: a
    head's columns of block t - 1 are quantized before block t's overwrite
    them."""
    heads, _, v_head_dim = w_ref.shape
    groups = heads // group
    pairs = group // 2
    slices = blocks * groups
    step = pl.program_id(0)
    # [T, H / 2, C] words: heads 2k and 2k + 1 of a token share a 32-bit word.
    p_words = p_hbm.bitcast(jnp.uint32)

    def fetch(s):
        """Slice ``s``: head pairs of group ``s % groups`` of token block
        ``s // groups``, each pair into its own [block_t, C] buffer."""
        rows = pl.ds((s // groups) * block_t, block_t)
        slot = s % UV_QUANT_SLOTS
        return [
            pltpu.make_async_copy(
                p_words.at[rows, (s % groups) * pairs + k],
                p_buf.at[slot, k],
                sems.at[slot],
            )
            for k in range(pairs)
        ]

    def body(y_new, y_old):
        """Rows of block ``step`` into ``y_new`` (when given) and the quant of
        block ``step - 1``'s rows in ``y_old`` (when given)."""
        if y_old is not None:
            scale_old = scale_buf[...]
            s_ref[...] = scale_old
        peak = None
        for g in range(groups):
            if y_new is not None:
                s = step * groups + g
                for c in fetch(s):
                    c.wait()

                @pl.when(s + UV_QUANT_SLOTS - 1 < slices)
                def _(s=s):
                    for c in fetch(s + UV_QUANT_SLOTS - 1):
                        c.start()

            for i in range(group):
                h = g * group + i
                cols = slice(h * v_head_dim, (h + 1) * v_head_dim)
                # Before the matmul below: y_new and y_old are one buffer.
                if y_old is not None:
                    yf = y_old[:, cols].astype(jnp.float32)
                    q_ref[:, cols] = jnp.clip(yf / scale_old, -q_max, q_max).astype(
                        q_ref.dtype
                    )
                if y_new is not None:
                    if i % 2 == 0:
                        pair = p_buf[s % UV_QUANT_SLOTS, i // 2]
                        half = pair.astype(jnp.uint16)
                    else:
                        half = (pair >> jnp.uint32(16)).astype(jnp.uint16)
                    x = jax.lax.bitcast_convert_type(half, p_hbm.dtype)
                    y = jnp.dot(x, w_ref[h], preferred_element_type=jnp.float32)
                    y = y.astype(y_new.dtype)
                    y_new[:, cols] = y
                    # max is exact in bf16: the amax of the bf16 rows.
                    peak = jnp.abs(y) if peak is None else jnp.maximum(peak, jnp.abs(y))
        if y_new is not None:
            amax = jnp.max(peak.astype(jnp.float32), axis=-1, keepdims=True)
            scale = amax / jnp.float32(q_max)
            scale_buf[...] = jnp.where(scale == 0, jnp.float32(1.0), scale)

    @pl.when(step == 0)
    def _():
        for s in range(min(UV_QUANT_SLOTS - 1, slices)):
            for c in fetch(s):
                c.start()
        body(y_buf, None)

    @pl.when((step > 0) & (step < blocks))
    def _():
        body(y_buf, y_buf)

    @pl.when(step == blocks)
    def _():
        body(None, y_buf)


def fused_project_uv_quant(
    partial: jax.Array,
    w_uv: jax.Array,
    q_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """``quantize_tensor(bmm(partial, w_uv) as [T, H * V], q_dtype)`` in one pass,
    bit for bit: ``partial [T, H, C]`` (the bf16 attention output, read in its
    own layout) by ``w_uv [H, C, V]`` into bf16 token-major rows, then their
    per-row quant (amax over the bf16 row, ``scale = amax / q_max`` with 0 -> 1).
    The bf16 rows never leave VMEM.

    The head-major operand of each head's matmul comes from the DMA: heads 2k
    and 2k + 1 of a token share a 32-bit word of ``partial``'s tiled layout, so
    each pair's ``[block, C]`` words copy into their own buffer and split into
    the two heads' rows with a shift and a narrowing, with no in-VMEM head
    transpose. Each block's quant runs one grid step later, beside the next
    block's matmuls. Pallas interpret mode cannot DMA from the bitcast ref, so
    there is no interpret path.

    Returns ``x_q [T, H * V]`` in ``q_dtype`` and ``x_scale [T, 1]`` f32.
    """
    tokens, heads, latent_dim = partial.shape
    v_head_dim = w_uv.shape[2]
    if partial.dtype.itemsize != 2:
        raise ValueError(
            f"fused_project_uv_quant reads head pairs as 32-bit words: partial "
            f"must be 16-bit, got {partial.dtype}"
        )
    plan = _uv_quant_plan(tokens, heads, latent_dim, v_head_dim, partial.dtype.itemsize)
    if w_uv.shape[:2] != (heads, latent_dim) or plan is None:
        raise ValueError(
            f"Unsupported fused_project_uv_quant shape (or over VMEM): "
            f"partial={partial.shape}, w_uv={w_uv.shape}"
        )
    block_t, group = plan
    width = heads * v_head_dim
    q_max = float(jnp.finfo(q_dtype).max)
    vmem = _uv_quant_vmem_limit()
    return pl.pallas_call(
        functools.partial(
            _uv_quant_kernel,
            blocks=tokens // block_t,
            block_t=block_t,
            group=group,
            q_max=q_max,
        ),
        # One step past the last block: step t quantizes block t - 1.
        grid=(tokens // block_t + 1,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(w_uv.shape, lambda t: (0, 0, 0), pipeline_mode=pl.Buffered(1)),
        ],
        out_specs=[
            pl.BlockSpec((block_t, width), lambda t: (jnp.maximum(t - 1, 0), 0)),
            pl.BlockSpec((block_t, 1), lambda t: (jnp.maximum(t - 1, 0), 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, width), q_dtype),
            jax.ShapeDtypeStruct((tokens, 1), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((UV_QUANT_SLOTS, group // 2, block_t, latent_dim), jnp.uint32),
            pltpu.SemaphoreType.DMA((UV_QUANT_SLOTS,)),
            pltpu.VMEM((block_t, width), partial.dtype),
            pltpu.VMEM((block_t, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem,
        ),
        name=f"fused_project_uv_quant_t{tokens}_h{heads}_v{v_head_dim}",
    )(partial, w_uv)


def mla_uv_o_proj(
    latent: jax.Array, w_uv: jax.Array, w_o: jax.Array, w_o_scale: jax.Array
) -> jax.Array:
    """``o_proj(bmm(latent, W_UV))`` for a per-channel W8A8 FP8 o_proj, as
    ``xla_quantized_matmul`` of the bmm rows (its fp8 rows and scales bit for
    bit; the fp8 matmul's f32 accumulation order is XLA's for the operand's
    layout): ``latent [T, H * C]`` (the attention output), ``w_uv [H, C, V]``,
    ``w_o [H * V, N]`` fp8 in the canonical ``(k, n)`` layout and its
    per-column scales ``w_o_scale [N]``.

    Buckets ``fused_project_uv_quant`` takes run it; the others (decode, under
    one token block, or a 32-bit latent) keep the XLA bmm and quantized
    matmul: one 64-token block of the kernel ran 46.7 us against XLA's 41.0 on
    tpu7x."""
    heads, latent_dim, v_head_dim = w_uv.shape
    attn = latent.reshape(-1, heads, latent_dim)
    tokens = attn.shape[0]
    if can_use_fused_project_uv_quant(
        tokens, heads, latent_dim, v_head_dim, attn.dtype.itemsize
    ):
        x_q, x_scale = fused_project_uv_quant(attn, w_uv, w_o.dtype)
        return xla_prequantized_matmul(x_q, x_scale, w_o, w_o_scale, latent.dtype)
    rows = jnp.swapaxes(jnp.matmul(jnp.swapaxes(attn, 0, 1), w_uv), 0, 1)
    return xla_quantized_matmul(rows.reshape(tokens, -1), w_o, w_o_scale)

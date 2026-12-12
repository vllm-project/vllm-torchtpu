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
"""Token-major MLA pre-merge value up-projection ``partial @ W_UV`` (Pallas).

When ``TPU_DCP_MLA_UV_BEFORE_MERGE`` projects each rank's partial attention
output ``[T, H, kv_lora_rank]`` through ``W_UV [H, kv_lora_rank, v_head_dim]``
before ``dcp_online_lse_combine``, a batched matmul over heads requires
transposing ``[T, H, C] -> [H, T, C]`` in HBM, multiplying, and transposing
``[H, T, V] -> [T, H, V]`` back.

``fused_project_uv`` tiles ``(block_t, block_h=8)`` directly in the token-major
``[T, H, D]`` layout shared by sparse MLA attention and ``dcp_online_lse_combine``,
performing the 8-head sublane swap inside VMEM on the XLU and running native
``bf16 x fp8`` / ``bf16 x bf16`` MXU dots with ``f32`` accumulation and
optional per-head channel scaling.

``fused_project_uv_quant`` is the same projection fused with the per-token fp8
quant of the o_proj input: it writes the quantized rows ``[T, H * V]`` the
o_proj matmul reads, instead of bf16 ``[T, H, V]``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

HEAD_BLOCK = 8
LANE_ALIGN = 128
MAX_TOKEN_BLOCK = 256
# fused_project_uv_vmem: heads per W_UV block (one bf16 sublane tile), and the
# largest bucket it takes (the decode buckets whose partial the DCP sparse MLA
# keeps in VMEM; the partial, the output and two W_UV blocks are ~18 MiB at 96).
VMEM_HEAD_BLOCK = 16
VMEM_MAX_TOKENS = 128
# Its footprint cap; the kernel asks for twice this at most (a v7x core has 64 MiB).
VMEM_MAX_BYTES = 24 * 1024 * 1024


def _vmem_footprint(
    tokens: int,
    heads: int,
    latent_dim: int,
    v_head_dim: int,
    out_itemsize: int,
    w_itemsize: int,
) -> int:
    """The partial, the output and two W_UV head blocks, in bytes."""
    return (
        tokens * heads * latent_dim * 2
        + tokens * heads * v_head_dim * out_itemsize
        + 2 * VMEM_HEAD_BLOCK * latent_dim * v_head_dim * w_itemsize
    )


def _choose_token_block(tokens: int) -> int:
    """Largest multiple of ``HEAD_BLOCK`` up to ``MAX_TOKEN_BLOCK`` that
    divides ``tokens``."""
    upper = min(tokens, MAX_TOKEN_BLOCK)
    for blk in range((upper // HEAD_BLOCK) * HEAD_BLOCK, 0, -HEAD_BLOCK):
        if tokens % blk == 0:
            return blk
    return 0


def can_use_fused_project_uv(
    tokens: int,
    heads: int,
    latent_dim: int,
    v_head_dim: int,
    partial_dtype_is_supported: bool = True,
    weight_dtype_is_supported: bool = True,
) -> bool:
    """Whether ``[tokens, heads, latent_dim] x [heads, latent_dim, v_head_dim]``
    is supported by ``fused_project_uv``."""
    if not (partial_dtype_is_supported and weight_dtype_is_supported):
        return False
    if (
        tokens < HEAD_BLOCK
        or tokens % HEAD_BLOCK != 0
        or heads < HEAD_BLOCK
        or heads % HEAD_BLOCK != 0
        or latent_dim < LANE_ALIGN
        or latent_dim % LANE_ALIGN != 0
        or v_head_dim < LANE_ALIGN
        or v_head_dim % LANE_ALIGN != 0
    ):
        return False
    return _choose_token_block(tokens) > 0


def can_use_fused_project_uv_vmem(
    tokens: int,
    heads: int,
    latent_dim: int,
    v_head_dim: int,
    out_itemsize: int = 2,
    w_itemsize: int = 2,
) -> bool:
    """Whether ``fused_project_uv_vmem`` takes ``[tokens, heads, latent_dim]``
    x ``[heads, latent_dim, v_head_dim]`` (``tokens`` compared only at the
    ``VMEM_MAX_TOKENS`` bucket edge) within ``VMEM_MAX_BYTES``."""
    return (
        tokens <= VMEM_MAX_TOKENS
        and can_use_fused_project_uv(tokens, heads, latent_dim, v_head_dim)
        and heads % VMEM_HEAD_BLOCK == 0
        and _vmem_footprint(
            tokens, heads, latent_dim, v_head_dim, out_itemsize, w_itemsize
        )
        <= VMEM_MAX_BYTES
    )


def fused_project_uv_vmem(
    partial: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None = None,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """``fused_project_uv`` for decode buckets, with the partial and the output
    whole in VMEM and W_UV streamed from HBM in double-buffered head blocks.

    The DCP sparse MLA leaves a decode bucket's partial in VMEM, and
    ``dcp_online_lse_combine`` reads its partial from VMEM: taking both ends
    there drops the HBM copy of the partial, its read back, and the output's
    write and read, leaving the W_UV stream as the kernel's HBM traffic."""
    out_dtype = jnp.dtype(out_dtype)
    tokens, heads, latent_dim = partial.shape
    _, _, v_head_dim = w_uv.shape
    if not can_use_fused_project_uv_vmem(
        tokens, heads, latent_dim, v_head_dim, out_dtype.itemsize, w_uv.dtype.itemsize
    ):
        raise ValueError(
            f"Unsupported fused_project_uv_vmem shape: partial={partial.shape}, "
            f"w_uv={w_uv.shape}"
        )
    hb = VMEM_HEAD_BLOCK
    n_blocks = heads // hb
    scaled = w_uv_scale is not None

    def kernel(*refs):
        if scaled:
            p_ref, w_hbm, s_ref, o_ref, w_buf, sem = refs
        else:
            p_ref, w_hbm, o_ref, w_buf, sem = refs
            s_ref = None

        def w_copy(b: int, slot: int):
            return pltpu.make_async_copy(
                w_hbm.at[pl.ds(b * hb, hb)], w_buf.at[slot], sem.at[slot]
            )

        w_copy(0, 0).start()
        for b in range(n_blocks):
            slot = b % 2
            if b + 1 < n_blocks:
                w_copy(b + 1, 1 - slot).start()
            w_copy(b, slot).wait()
            p_htc = jnp.swapaxes(p_ref[:, pl.ds(b * hb, hb), :], 0, 1)
            outs = []
            for sub in range(hb):
                acc = jnp.dot(
                    p_htc[sub], w_buf[slot, sub], preferred_element_type=jnp.float32
                )
                if s_ref is not None:
                    acc = acc * s_ref[pl.ds(b * hb + sub, 1), :]
                outs.append(acc.astype(out_dtype))
            o_ref[:, pl.ds(b * hb, hb), :] = jnp.swapaxes(jnp.stack(outs, axis=0), 0, 1)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    operands = [
        partial if partial.dtype == jnp.bfloat16 else partial.astype(jnp.bfloat16),
        w_uv,
    ]
    in_specs = [vmem, pl.BlockSpec(memory_space=pl.ANY)]
    if scaled:
        operands.append(w_uv_scale.astype(jnp.float32).reshape(heads, v_head_dim))
        in_specs.append(vmem)
    # Operands and W_UV buffers, doubled for the transposed head blocks.
    vmem_bytes = _vmem_footprint(
        tokens,
        heads,
        latent_dim,
        v_head_dim,
        out_dtype.itemsize,
        w_uv.dtype.itemsize,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, heads, v_head_dim), out_dtype),
        in_specs=in_specs,
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((2, hb, latent_dim, v_head_dim), w_uv.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=2 * vmem_bytes),
        interpret=interpret,
        name=f"fused_project_uv_vmem_t{tokens}_h{heads}_v{v_head_dim}"
        + ("" if scaled else "_unscaled"),
    )(*operands)


def fused_project_uv(
    partial: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None = None,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Project ``partial [T, H, C]`` by ``w_uv [H, C, V]`` (and optional
    ``w_uv_scale [H, 1, V]`` or ``[H, V]``) into token-major ``[T, H, V]``."""
    out_dtype = jnp.dtype(out_dtype)
    if partial.ndim != 3 or w_uv.ndim != 3:
        raise ValueError(
            f"fused_project_uv expects 3D partial [T, H, C] and w_uv [H, C, V], "
            f"got {partial.shape} and {w_uv.shape}"
        )
    tokens, heads, latent_dim = partial.shape
    w_heads, w_latent, v_head_dim = w_uv.shape
    if (heads, latent_dim) != (w_heads, w_latent):
        raise ValueError(
            f"partial shape {partial.shape} incompatible with w_uv {w_uv.shape}"
        )
    block_t = _choose_token_block(tokens)
    if not can_use_fused_project_uv(tokens, heads, latent_dim, v_head_dim):
        raise ValueError(
            f"Unsupported fused_project_uv shape: partial={partial.shape}, "
            f"w_uv={w_uv.shape}"
        )

    p_in = (
        partial
        if partial.dtype == jnp.bfloat16
        else partial.astype(jnp.bfloat16)
    )
    try:
        vmem_limit = (
            None
            if interpret
            else pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
        )
    except ValueError:
        vmem_limit = None
    # Head-outer grid keeps each 8-head W_UV block pinned in VMEM across token
    # tiles; for decode buckets <= 256 tokens, block_t == tokens executes a
    # single MXU pass per 8-head weight block instead of reloading W_UV per
    # 16-row strip.
    grid = (heads // HEAD_BLOCK, tokens // block_t)

    if w_uv_scale is not None:
        scale_hv = w_uv_scale.astype(jnp.float32).reshape(heads, v_head_dim)

        def _scaled_kernel(p_ref, w_ref, s_ref, o_ref):
            p_htc = jnp.swapaxes(p_ref[...], 0, 1)
            sc_hv = s_ref[...]
            outs = []
            for sub in range(HEAD_BLOCK):
                acc = jnp.dot(
                    p_htc[sub],
                    w_ref[sub],
                    preferred_element_type=jnp.float32,
                )
                outs.append((acc * sc_hv[sub : sub + 1]).astype(out_dtype))
            o_ref[...] = jnp.swapaxes(jnp.stack(outs, axis=0), 0, 1)

        return pl.pallas_call(
            _scaled_kernel,
            out_shape=jax.ShapeDtypeStruct(
                (tokens, heads, v_head_dim), out_dtype
            ),
            grid=grid,
            in_specs=[
                pl.BlockSpec(
                    (block_t, HEAD_BLOCK, latent_dim), lambda h, t: (t, h, 0)
                ),
                pl.BlockSpec(
                    (HEAD_BLOCK, latent_dim, v_head_dim), lambda h, t: (h, 0, 0)
                ),
                pl.BlockSpec((HEAD_BLOCK, v_head_dim), lambda h, t: (h, 0)),
            ],
            out_specs=pl.BlockSpec(
                (block_t, HEAD_BLOCK, v_head_dim), lambda h, t: (t, h, 0)
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit,
            ),
            interpret=interpret,
            name=f"fused_project_uv_t{tokens}_h{heads}_v{v_head_dim}",
        )(p_in, w_uv, scale_hv)

    def _unscaled_kernel(p_ref, w_ref, o_ref):
        p_htc = jnp.swapaxes(p_ref[...], 0, 1)
        outs = [
            jnp.dot(
                p_htc[sub],
                w_ref[sub],
                preferred_element_type=jnp.float32,
            ).astype(out_dtype)
            for sub in range(HEAD_BLOCK)
        ]
        o_ref[...] = jnp.swapaxes(jnp.stack(outs, axis=0), 0, 1)

    return pl.pallas_call(
        _unscaled_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, heads, v_head_dim), out_dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec(
                (block_t, HEAD_BLOCK, latent_dim), lambda h, t: (t, h, 0)
            ),
            pl.BlockSpec(
                (HEAD_BLOCK, latent_dim, v_head_dim), lambda h, t: (h, 0, 0)
            ),
        ],
        out_specs=pl.BlockSpec(
            (block_t, HEAD_BLOCK, v_head_dim), lambda h, t: (t, h, 0)
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
        name=f"fused_project_uv_unscaled_t{tokens}_h{heads}_v{v_head_dim}",
    )(p_in, w_uv)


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
    """The input slice ring, single-buffered W_UV, two blocks of bf16 rows and
    the double-buffered fp8 rows and (lane-padded f32) scales, plus the carried
    scales."""
    width = heads * v_head_dim
    return (
        UV_QUANT_SLOTS * block_t * group * latent_dim * itemsize
        + heads * latent_dim * v_head_dim * itemsize
        + 2 * block_t * width * itemsize
        + 2 * block_t * (width + LANE_ALIGN * 4)
        + block_t * LANE_ALIGN * 4
    )


def can_use_fused_project_uv_quant(
    tokens: int, heads: int, latent_dim: int, v_head_dim: int
) -> bool:
    """Whether ``fused_project_uv_quant`` serves ``[tokens, heads, latent_dim]``
    x ``[heads, latent_dim, v_head_dim]``: whole token blocks, whole 8-head
    sublane groups and lane-aligned latent and value widths."""
    return (
        tokens >= UV_QUANT_TOKEN_BLOCK
        and tokens % UV_QUANT_TOKEN_BLOCK == 0
        and heads % HEAD_BLOCK == 0
        and latent_dim % LANE_ALIGN == 0
        and v_head_dim % LANE_ALIGN == 0
    )


def _uv_quant_kernel(
    p_hbm,
    w_ref,
    q_ref,
    s_ref,
    p_buf,
    sems,
    y_even,
    y_odd,
    scale_buf,
    *,
    blocks,
    block_t,
    group,
    q_max,
):
    """Grid step t projects token block t (t < blocks) into its bf16 rows and
    quantizes block t - 1's rows (t > 0), one head of each at a time, so the
    quant's vector work fills the MXU's gaps."""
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
                def _():
                    for c in fetch(s + UV_QUANT_SLOTS - 1):
                        c.start()

            for i in range(group):
                h = g * group + i
                cols = slice(h * v_head_dim, (h + 1) * v_head_dim)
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
                if y_old is not None:
                    yf = y_old[:, cols].astype(jnp.float32)
                    q_ref[:, cols] = jnp.clip(yf / scale_old, -q_max, q_max).astype(
                        q_ref.dtype
                    )
        if y_new is not None:
            amax = jnp.max(peak.astype(jnp.float32), axis=-1, keepdims=True)
            scale = amax / jnp.float32(q_max)
            scale_buf[...] = jnp.where(scale == 0, jnp.float32(1.0), scale)

    @pl.when(step == 0)
    def _():
        for s in range(min(UV_QUANT_SLOTS - 1, slices)):
            for c in fetch(s):
                c.start()
        body(y_even, None)

    for parity, (y_new, y_old) in enumerate(((y_even, y_odd), (y_odd, y_even))):

        @pl.when((step > 0) & (step < blocks) & (step % 2 == parity))
        def _():
            body(y_new, y_old)

    @pl.when(step == blocks)
    def _():
        body(None, y_odd if blocks % 2 == 0 else y_even)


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
    if w_uv.shape[:2] != (heads, latent_dim) or not can_use_fused_project_uv_quant(
        tokens, heads, latent_dim, v_head_dim
    ):
        raise ValueError(
            f"Unsupported fused_project_uv_quant shape: partial={partial.shape}, "
            f"w_uv={w_uv.shape}"
        )
    if partial.dtype.itemsize != 2:
        raise ValueError(
            f"fused_project_uv_quant reads head pairs as 32-bit words: partial "
            f"must be 16-bit, got {partial.dtype}"
        )
    width = heads * v_head_dim
    q_max = float(jnp.finfo(q_dtype).max)
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8

    def need_bytes(block_t: int, group: int) -> int:
        return _uv_quant_vmem_bytes(
            block_t, group, heads, latent_dim, v_head_dim, partial.dtype.itemsize
        )

    block_t, group = _uv_quant_blocks(
        tokens, heads, lambda b, g: need_bytes(b, g) <= vmem
    )
    need = need_bytes(block_t, group)
    if need > vmem:
        raise ValueError(
            f"fused_project_uv_quant: {heads} heads x {latent_dim} x {v_head_dim} "
            f"need {need} bytes of VMEM at {block_t} tokens, over {vmem}"
        )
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
            pltpu.VMEM((block_t, width), partial.dtype),
            pltpu.VMEM((block_t, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem,
        ),
        name=f"fused_project_uv_quant_t{tokens}_h{heads}_v{v_head_dim}",
    )(partial, w_uv)

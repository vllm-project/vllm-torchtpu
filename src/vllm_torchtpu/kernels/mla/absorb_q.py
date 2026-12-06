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
"""MLA query absorption `q_nope @ W_UK`, read and written token-major (Pallas).

The MLA attention kernels take q token-major, `[T, H, kv_lora_rank]`, but a
batched matmul over heads is head-major: XLA transposes q_nope to
`[H, T, nope]`, multiplies, and transposes the result back. This kernel reads
q_nope and writes the absorbed q token-major.

`absorb_q_head` takes the q projection's output `[T, H * (nope + rope)]` as
the projection writes it and returns the absorbed q and, in the attention
kernel's head-major tiles, the last `HEAD_TAIL_LANES` lanes of each head (all the
attention kernel reads of the raw q head), so XLA never copies the whole q
into the attention kernel's layout.

`absorb_q_full` (TPU_MLA_ABSORB_FULL_Q) is that kernel on the q_b projection
output itself, `[T, H * head_dim]`, handed over without any per-head view of q
(tokens on sublanes, as q_b wrote it); below `MIN_TOKENS` it takes XLA's einsum
on the per-head view instead.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Tokens per grid step, measured fastest at 64 heads x 512; 256 does not fit
# VMEM beside W_UK.
MAX_BLOCK_TOKENS = 128
# Below this, XLA's matmul is as fast: it prefetches W_UK into VMEM under the
# previous op, while the kernel has to read it itself (measured at decode).
MIN_TOKENS = 256
# High-batch decode range [DECODE_HGRP_MIN_TOKENS, MIN_TOKENS) at >= 64 heads:
# head-grouped Pallas (`grid = (H // 8,)`) double-buffers 8-head W_UK blocks and
# writes `[T, H, R]` directly in token-major layout, avoiding XLA's post-einsum
# `[H, T, R] -> [T, H, R]` relayout copy while remaining 0-ULP bit-identical.
DECODE_HGRP_MIN_TOKENS = 112
DECODE_HGRP_HEADS = 8
# The raw q head lanes the sparse MLA attention kernel reads with its
# in-kernel rope: q_nope[128:192] | q_pe.
HEAD_TAIL_LANES = 128


def _kernel(q_ref, w_ref, o_ref):
    q = pltpu.einshape("thd->htd", q_ref[...])
    out = [
        jnp.dot(q[h], w_ref[h], preferred_element_type=jnp.float32)
        for h in range(q.shape[0])
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out).astype(o_ref.dtype))


def _kernel_flat(q_ref, w_ref, o_ref, *, head_stride: int):
    heads, nope, _ = w_ref.shape
    nope_aligned = pl.cdiv(nope, 128) * 128
    out = [
        jnp.dot(
            q_ref[:, h * head_stride : h * head_stride + nope_aligned][:, :nope],
            w_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(o_ref.dtype)
        for h in range(heads)
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out))


def _head_kernel(q_ref, w_ref, o_ref, pe_ref):
    heads, nope, _ = w_ref.shape
    width = q_ref.shape[1] // heads
    lanes = pe_ref.shape[2]
    out = [
        jnp.dot(
            q_ref[:, h * width : h * width + nope],
            w_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(o_ref.dtype)
        for h in range(heads)
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out))
    pe = [q_ref[:, (h + 1) * width - lanes : (h + 1) * width] for h in range(heads)]
    pe_ref[...] = pltpu.einshape("htd->thd", jnp.stack(pe))


def head_block_tokens(
    tokens: int,
    heads: int,
    width: int,
    nope: int,
    rank: int,
    itemsize: int,
    vmem: int,
    sublanes: int,
) -> int:
    """The largest power-of-two token block of `absorb_q_head` whose VMEM fits
    `vmem` beside the single-buffered W_UK: per token, the double-buffered
    input row and both outputs, and the stacked copy of each output the
    kernel builds before its relayout. 256 tokens at 32 heads, 128 at 64
    (heads x nope 192 x rank 512, bf16, 56 MiB)."""
    w_uk = heads * nope * rank
    per_token = heads * (2 * width + 3 * rank + 3 * HEAD_TAIL_LANES)
    fit = (vmem // itemsize - w_uk) // per_token
    # Token blocks are a multiple of the sublane count.
    if fit < sublanes:
        raise ValueError(
            f"absorb_q_head: {heads} heads x {width} x rank {rank} leave VMEM "
            f"for {fit} tokens per block, under {sublanes}"
        )
    return min(tokens, 1 << (fit.bit_length() - 1))


def absorb_q_head(q2d: jax.Array, w_uk_t: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`out[t, h] = q[t, h, :nope] @ w_uk_t[h]` (the same bits as `absorb_q`
    of that slice) and `pe[t, h] = q[t, h, -HEAD_TAIL_LANES:]`, with `q` the
    `[T, H, nope + rope]` view of `q2d`.

    Args:
      q2d: `[T, H * (nope + rope)]`, q_nope in the first `nope` lanes of each
        head; `T >= MIN_TOKENS`.
      w_uk_t: `[H, nope, R]`.

    Returns:
      `[T, H, R]` and `[T, H, HEAD_TAIL_LANES]` in `q2d.dtype`.
    """
    tokens = q2d.shape[0]
    heads, nope, rank = w_uk_t.shape
    pe_lanes = HEAD_TAIL_LANES
    assert tokens >= MIN_TOKENS, tokens
    info = pltpu.get_tpu_info()
    vmem_limit = info.vmem_capacity_bytes * 7 // 8
    width = q2d.shape[1] // heads
    block = head_block_tokens(
        tokens,
        heads,
        width,
        nope,
        rank,
        q2d.dtype.itemsize,
        vmem_limit,
        info.num_sublanes,
    )
    return pl.pallas_call(
        _head_kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=[
            pl.BlockSpec((block, q2d.shape[1]), lambda i: (i, 0)),
            pl.BlockSpec(
                w_uk_t.shape, lambda i: (0, 0, 0), pipeline_mode=pl.Buffered(1)
            ),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, heads, pe_lanes), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), q2d.dtype),
            jax.ShapeDtypeStruct((tokens, heads, pe_lanes), q2d.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
    )(q2d, w_uk_t)


def absorb_q_full(q: jax.Array, w_uk_t: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`absorb_q(q.reshape(T, H, head_dim)[..., :nope], w_uk_t)` and the raw
    rope lanes, both read in one pass over q as the q_b projection wrote it
    (TPU_MLA_ABSORB_FULL_Q).

    From `MIN_TOKENS` on this is `absorb_q_head`: per head, the same
    (block, nope) @ (nope, R) product over a 128-aligned lane slice of the
    (block, H * head_dim) input block, with its token block sized from VMEM
    (`head_block_tokens`: 128 tokens at 64 heads x 256 lanes x rank 512 in
    bf16). Below it, XLA's einsum on the per-head view, as `absorb_q` takes.

    Args:
      q: `[T, H * head_dim]`, each head's nope channels first.
      w_uk_t: `[H, nope, R]`, `nope <= head_dim`.

    Returns:
      `[T, H, R]` in `q.dtype`, bit-identical to `absorb_q` on the slice, and
      `q.reshape(T, H, head_dim)[..., -HEAD_TAIL_LANES:]` (`[T, H, 128]`,
      un-roped: q_pe in its last `head_dim - nope` lanes) -- the lanes of the
      raw q head the TPU_MLA_DECODE_PROLOGUE kernel reads, without the
      `[T, H, head_dim]` relayout of q.
    """
    tokens, width = q.shape
    heads, nope, _ = w_uk_t.shape
    head_dim = width // heads
    if head_dim * heads != width or nope > head_dim or head_dim % 128:
        raise ValueError(
            f"q {q.shape} is not [T, {heads} * head_dim] with a 128-aligned "
            f"head_dim >= nope ({nope})"
        )
    if tokens < MIN_TOKENS:
        q3 = q.reshape(tokens, heads, head_dim)
        return absorb_q(q3[..., :nope], w_uk_t), q3[..., -HEAD_TAIL_LANES:]
    return absorb_q_head(q, w_uk_t)


def _absorb_q_impl(
    q_nope: jax.Array, w_uk_t: jax.Array, *, interpret: bool = False
) -> jax.Array:
    heads, nope, rank = w_uk_t.shape
    if q_nope.ndim == 2:
        tokens, total_width = q_nope.shape
        if total_width % heads != 0:
            raise ValueError(
                f"2D q_nope width ({total_width}) must be divisible by heads ({heads})"
            )
        head_stride = total_width // heads
        if head_stride < nope:
            raise ValueError(
                f"2D q_nope head_stride ({head_stride}) must be >= nope ({nope})"
            )
        nope_aligned = pl.cdiv(nope, 128) * 128
        sublane_tile = 8 * max(1, 4 // jnp.dtype(q_nope.dtype).itemsize)
        if (
            tokens >= MIN_TOKENS
            and tokens % sublane_tile == 0
            and head_stride % 128 == 0
            and head_stride >= nope_aligned
            and heads % 8 == 0
            and rank % 128 == 0
        ):
            block = min(tokens, MAX_BLOCK_TOKENS)
            if block % sublane_tile == 0 or block == tokens:
                vmem_limit = (
                    None
                    if interpret
                    else pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8
                )
                return pl.pallas_call(
                    functools.partial(_kernel_flat, head_stride=head_stride),
                    grid=(pl.cdiv(tokens, block),),
                    in_specs=[
                        pl.BlockSpec((block, total_width), lambda i: (i, 0)),
                        # Read once: the index never changes.
                        pl.BlockSpec(
                            w_uk_t.shape,
                            lambda i: (0, 0, 0),
                            pipeline_mode=pl.Buffered(1),
                        ),
                    ],
                    out_specs=pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
                    out_shape=jax.ShapeDtypeStruct((tokens, heads, rank), q_nope.dtype),
                    compiler_params=pltpu.CompilerParams(
                        dimension_semantics=("parallel",),
                        vmem_limit_bytes=vmem_limit,
                    ),
                    interpret=interpret,
                )(q_nope, w_uk_t)
        q_nope = q_nope.reshape(tokens, heads, head_stride)[:, :, :nope]
    elif q_nope.ndim == 3:
        tokens, q_heads, q_nope_dim = q_nope.shape
        if (q_heads, q_nope_dim) != (heads, nope):
            raise ValueError(
                f"q_nope shape {q_nope.shape} incompatible with w_uk_t {w_uk_t.shape}"
            )
    else:
        raise ValueError(f"q_nope must be 2D or 3D, got {q_nope.shape}")

    if tokens < MIN_TOKENS:
        if (
            not interpret
            and q_nope.dtype == jnp.bfloat16
            and w_uk_t.dtype == jnp.bfloat16
            and tokens >= DECODE_HGRP_MIN_TOKENS
            and heads >= 64
            and heads % DECODE_HGRP_HEADS == 0
            and nope >= 128
            and nope % 64 == 0
            and rank % 128 == 0
        ):
            try:
                info = pltpu.get_tpu_info()
            except ValueError:
                info = None
            if info is not None:
                target_vmem = (24 if tokens >= 192 else 16) * 1024 * 1024
                vmem_limit = min(info.vmem_capacity_bytes * 7 // 8, target_vmem)
                return _pallas_absorb_decode_hgrp(
                    q_nope, w_uk_t, vmem_limit_bytes=vmem_limit
                )
        out = jnp.einsum(
            "thd,hdr->thr", q_nope, w_uk_t, preferred_element_type=jnp.float32
        )
        return out.astype(q_nope.dtype)
    block = min(tokens, MAX_BLOCK_TOKENS)
    vmem_limit = (
        None if interpret else pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8
    )
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=[
            pl.BlockSpec((block, heads, nope), lambda i: (i, 0, 0)),
            # Read once: the index never changes.
            pl.BlockSpec(
                w_uk_t.shape, lambda i: (0, 0, 0), pipeline_mode=pl.Buffered(1)
            ),
        ],
        out_specs=pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, heads, rank), q_nope.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
    )(q_nope, w_uk_t)


def _pallas_absorb_decode_hgrp(
    q_nope: jax.Array, w_uk_t: jax.Array, *, vmem_limit_bytes: int
) -> jax.Array:
    """Head-grouped decode `absorb_q` (`grid = (H // 8,)`) for `112 <= T < 256`.

    Streams 8-head `W_UK` blocks (`[8, nope, rank]`) with `q_nope` head groups
    `[t_pad, 8, nope]` and writes `[t_pad, 8, rank]` directly in token-major HBM
    layout, eliminating XLA's post-einsum `[H, T, R] -> [T, H, R]` relayout copy
    while remaining 0-ULP bit-identical.
    """
    tokens, heads, nope = q_nope.shape
    _, _, rank = w_uk_t.shape
    grp = DECODE_HGRP_HEADS
    t_pad = pl.cdiv(tokens, 8) * 8
    qp = (
        jnp.pad(q_nope, ((0, t_pad - tokens), (0, 0), (0, 0)))
        if t_pad != tokens
        else q_nope
    )

    def _k(q_ref, w_ref, o_ref):
        q_htd = pltpu.einshape("thd->htd", q_ref[...])
        outs = [
            jnp.dot(
                q_htd[h], w_ref[h], preferred_element_type=jnp.float32
            ).astype(o_ref.dtype)
            for h in range(grp)
        ]
        o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(outs))

    y = pl.pallas_call(
        _k,
        grid=(heads // grp,),
        in_specs=[
            pl.BlockSpec((t_pad, grp, nope), lambda g: (0, g, 0)),
            pl.BlockSpec((grp, nope, rank), lambda g: (g, 0, 0)),
        ],
        out_specs=pl.BlockSpec((t_pad, grp, rank), lambda g: (0, g, 0)),
        out_shape=jax.ShapeDtypeStruct((t_pad, heads, rank), q_nope.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=f"absorb_q_decode_hgrp_t{t_pad}_h{heads}",
    )(qp, w_uk_t)
    return y[:tokens] if t_pad != tokens else y


def absorb_q(q_nope: jax.Array, w_uk_t: jax.Array) -> jax.Array:
    """`out[t, h] = q_nope[t, h] @ w_uk_t[h]`.

    Args:
      q_nope: `[T, H, nope]` or flat `[T, H * head_stride]` (`head_stride >= nope`).
      w_uk_t: `[H, nope, R]`.

    Returns:
      `[T, H, R]` in `q_nope.dtype`.
    """
    return _absorb_q_impl(q_nope, w_uk_t)


_FUSED_QB_HEAD_GROUP = 8
_FUSED_QB_LANES = 128


def _fused_qb_vmem_bytes(
    block_t: int, k_dim: int, head_dim: int, nope: int, rank: int
) -> int:
    """Estimated double-buffered + live VMEM bytes for one `fused_qb_absorb` block."""
    grp = _FUSED_QB_HEAD_GROUP
    grp_cols = grp * head_dim
    pe_lanes = HEAD_TAIL_LANES
    fixed = (
        2 * k_dim * grp_cols  # wqb_ref (fp8)
        + 2 * 8 * grp_cols * 4  # sqb_ref (f32, padded to 8 sublanes)
        + 2 * grp * nope * rank * 2  # wuk_ref (bf16)
    )
    per_tok = (
        2 * k_dim  # qq_ref (fp8)
        + 2 * _FUSED_QB_LANES * 4  # qs_ref (f32)
        + grp_cols * (4 + 2)  # q_f32 + q_g
        + 3 * grp * rank * 2  # double-buffered o_ref + stacked out_g
        + 3 * grp * pe_lanes * 2  # double-buffered pe_ref + stacked pe_g
    )
    return fixed + block_t * per_tok


def _fused_qb_block_t(
    tokens: int,
    k_dim: int,
    head_dim: int,
    nope: int,
    rank: int,
    vmem_limit: int,
) -> int:
    """Block token height for `fused_qb_absorb`: 256 or 128 when evenly divisible
    and VMEM fits, else `tokens` directly for smaller 16-aligned buckets."""
    if (
        tokens >= 256
        and tokens % 256 == 0
        and _fused_qb_vmem_bytes(256, k_dim, head_dim, nope, rank) <= vmem_limit
    ):
        return 256
    if tokens >= _FUSED_QB_LANES and tokens % _FUSED_QB_LANES == 0:
        return _FUSED_QB_LANES
    return tokens


def can_use_fused_qb_absorb(
    q_q: jax.Array,
    q_scale: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    *,
    min_tokens: int = MIN_TOKENS,
) -> bool:
    """Whether `fused_qb_absorb` serves these shapes and dtypes."""
    if q_q.ndim != 2 or w_qb.ndim != 2 or s_qb.ndim != 1 or w_uk_t.ndim != 3:
        return False
    tokens, k_dim = q_q.shape
    heads, nope, rank = w_uk_t.shape
    if min_tokens >= MIN_TOKENS:
        if tokens < min_tokens or tokens % _FUSED_QB_LANES != 0:
            return False
    elif tokens < min_tokens or tokens % 16 != 0:
        return False
    if k_dim <= 0 or k_dim % _FUSED_QB_LANES != 0:
        return False
    if heads < _FUSED_QB_HEAD_GROUP or heads % _FUSED_QB_HEAD_GROUP != 0:
        return False
    if w_qb.shape[0] != k_dim or w_qb.shape[1] % heads != 0:
        return False
    head_dim = w_qb.shape[1] // heads
    if head_dim < max(nope, HEAD_TAIL_LANES) or head_dim % _FUSED_QB_LANES != 0:
        return False
    if rank <= 0 or rank % _FUSED_QB_LANES != 0:
        return False
    if q_q.dtype != jnp.float8_e4m3fn or w_qb.dtype != jnp.float8_e4m3fn:
        return False
    if s_qb.shape != (heads * head_dim,) or s_qb.dtype != jnp.float32:
        return False
    if q_scale.dtype != jnp.float32 or q_scale.size != tokens:
        return False
    if w_uk_t.dtype != jnp.bfloat16:
        return False
    try:
        info = pltpu.get_tpu_info()
    except ValueError:
        return False
    vmem_limit = info.vmem_capacity_bytes * 3 // 4
    check_bt = _fused_qb_block_t(tokens, k_dim, head_dim, nope, rank, vmem_limit)
    if check_bt < _FUSED_QB_LANES:
        check_bt = tokens
    elif (
        _fused_qb_vmem_bytes(_FUSED_QB_LANES, k_dim, head_dim, nope, rank) > vmem_limit
    ):
        return False
    if _fused_qb_vmem_bytes(check_bt, k_dim, head_dim, nope, rank) > vmem_limit:
        return False
    return info.num_cores == 1 and info.is_matmul_supported(
        jnp.float8_e4m3fn, jnp.float8_e4m3fn
    )


def fused_qb_absorb(
    q_q: jax.Array,
    q_scale: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Fused `q_b_proj` + `absorb_q_head` in one Pallas kernel:
    `absorb_q_head(xla_prequantized_matmul(q_q, q_scale, w_qb, s_qb, bf16), w_uk_t)`
    with the intermediate `[T, H * head_dim]` bf16 tensor kept in VMEM per
    8-head group instead of written to and re-read from HBM. Bit-identical."""
    tokens, k_dim = q_q.shape
    heads, nope, rank = w_uk_t.shape
    head_dim = w_qb.shape[1] // heads
    grp = _FUSED_QB_HEAD_GROUP
    lanes = _FUSED_QB_LANES
    pe_lanes = HEAD_TAIL_LANES
    vmem_limit = pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    block_t = _fused_qb_block_t(tokens, k_dim, head_dim, nope, rank, vmem_limit)
    q_s_b = jnp.broadcast_to(q_scale.reshape(tokens, 1), (tokens, lanes))
    s_qb_2d = s_qb.reshape(1, heads * head_dim)
    bf16, f32 = jnp.bfloat16, jnp.float32

    def _kern(qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, o_ref, pe_ref):
        qs = qs_ref[:, 0:1]
        q_f32 = jnp.dot(qq_ref[...], wqb_ref[...], preferred_element_type=f32)
        q_g = (q_f32 * qs * sqb_ref[...]).astype(bf16)
        out_g = [
            jnp.dot(
                q_g[:, h * head_dim : h * head_dim + nope],
                wuk_ref[h],
                preferred_element_type=f32,
            ).astype(bf16)
            for h in range(grp)
        ]
        o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out_g))
        pe_g = [
            q_g[:, (h + 1) * head_dim - pe_lanes : (h + 1) * head_dim]
            for h in range(grp)
        ]
        pe_ref[...] = pltpu.einshape("htd->thd", jnp.stack(pe_g))

    grp_cols = grp * head_dim
    return pl.pallas_call(
        _kern,
        grid=(heads // grp, tokens // block_t),
        in_specs=[
            pl.BlockSpec((block_t, k_dim), lambda g, t: (t, 0)),
            pl.BlockSpec((block_t, lanes), lambda g, t: (t, 0)),
            pl.BlockSpec((k_dim, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((1, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((grp, nope, rank), lambda g, t: (g, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block_t, grp, rank), lambda g, t: (t, g, 0)),
            pl.BlockSpec((block_t, grp, pe_lanes), lambda g, t: (t, g, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), bf16),
            jax.ShapeDtypeStruct((tokens, heads, pe_lanes), bf16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"fused_qb_absorb_t{tokens}_h{heads}",
    )(q_q, q_s_b, w_qb, s_qb_2d, w_uk_t)

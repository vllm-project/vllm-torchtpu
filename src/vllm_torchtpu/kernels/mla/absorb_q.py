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

`absorb_q_rope` is `absorb_q_head`'s absorption for attention without query
replication: it also ropes q_pe in the same pass and returns it roped, so the
caller needs no per-head view of q at all.
"""

import functools
from typing import Any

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
    per_token_extra: int = 0,
) -> int:
    """The largest power-of-two token block of `absorb_q_head` whose VMEM fits
    `vmem` beside the single-buffered W_UK: per token, the double-buffered
    input row and both outputs, and the stacked copy of each output the
    kernel builds before its relayout, plus `per_token_extra` bytes. 256
    tokens at 32 heads, 128 at 64 (heads x nope 192 x rank 512, bf16, 56 MiB)."""
    w_uk = heads * nope * rank
    per_token = heads * (2 * width + 3 * rank + 3 * HEAD_TAIL_LANES)
    per_token += -(-per_token_extra // itemsize)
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


def _rope_pair(
    a: jax.Array, b: jax.Array, c: jax.Array, s: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """NeoX rope of two heads' q_pe, each in the last half of a raw q head's
    tail (`a`, `b`: `[N, HEAD_TAIL_LANES]`), roped side by side in one vreg
    column. Returns `[q_pe | 0]` of each, in `a.dtype`. `c` / `s` are f32 rows
    broadcastable to `a`, `[cos, cos, cos, cos]` / `[-sin, sin, -sin, sin]`
    (`mla_q_rope_table`). Each product is rounded to `a.dtype` before the add,
    as XLA evaluates the bf16 rope (the arithmetic of the sparse MLA kernel's
    `rope_q_block`)."""
    lanes = a.shape[-1]
    rope, half = lanes // 2, lanes // 4
    lane = jax.lax.broadcasted_iota(jnp.int32, a.shape, a.ndim - 1)
    roll = functools.partial(pltpu.roll, axis=a.ndim - 1)
    lo = lane < rope
    x = jnp.where(lo, roll(a.astype(jnp.float32), rope), b.astype(jnp.float32))
    # rot(x) = [x2, x1] within each head's rope lanes.
    rot = jnp.where(lane % rope < half, roll(x, lanes - half), roll(x, half))
    r = (x * c).astype(a.dtype).astype(jnp.float32) + (rot * s).astype(a.dtype).astype(
        jnp.float32
    )
    return (
        jnp.where(lo, r, 0.0).astype(a.dtype),
        jnp.where(lo, roll(r, rope), 0.0).astype(a.dtype),
    )


def _head_rope_kernel(q_ref, w_ref, tab_ref, o_ref, pe_ref):
    heads, nope, _ = w_ref.shape
    width = q_ref.shape[1] // heads
    out = [
        jnp.dot(
            q_ref[:, h * width : h * width + nope],
            w_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(o_ref.dtype)
        for h in range(heads)
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out))
    c = tab_ref[:, :HEAD_TAIL_LANES]
    s = tab_ref[:, HEAD_TAIL_LANES:]

    def tail(h):
        return q_ref[:, (h + 1) * width - HEAD_TAIL_LANES : (h + 1) * width]

    pe = []
    for h in range(0, heads, 2):
        pe.extend(_rope_pair(tail(h), tail(h + 1), c, s))
    pe_ref[...] = pltpu.einshape("htd->thd", jnp.stack(pe))[:, :, : pe_ref.shape[2]]


def absorb_q_rope(
    q2d: jax.Array, w_uk_t: jax.Array, rope_tab: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`absorb_q_head`'s absorption, plus q_pe roped in the same pass: one
    read of the q projection's output and no `[T, H, nope + rope]` view of it.

    Args:
      q2d: `[T, H * (nope + rope)]`, H even, each head's nope lanes first and
        its `HEAD_TAIL_LANES // 2` rope lanes last, in NeoX half-split order;
        `T >= MIN_TOKENS`.
      w_uk_t: `[H, nope, R]`.
      rope_tab: f32 `[T, 2 * HEAD_TAIL_LANES]`, `mla_q_rope_table` flattened
        (C lanes, then S lanes, per token).

    Returns:
      `[T, H, R]`, the same bits as `absorb_q` of the nope slice, and `[T, H,
      rope]`, the same bits as XLA's bf16 NeoX rope of the rope slice.
    """
    tokens = q2d.shape[0]
    heads, nope, rank = w_uk_t.shape
    width = q2d.shape[1] // heads
    rope = width - nope
    if (
        width * heads != q2d.shape[1]
        or width % HEAD_TAIL_LANES
        or heads % 2
        or 2 * rope != HEAD_TAIL_LANES
        or rope_tab.shape != (tokens, 2 * HEAD_TAIL_LANES)
    ):
        raise ValueError(
            f"absorb_q_rope: q {q2d.shape}, w_uk_t {w_uk_t.shape}, rope table "
            f"{rope_tab.shape} are not an even head count of "
            f"{HEAD_TAIL_LANES}-aligned heads, {HEAD_TAIL_LANES // 2} rope lanes "
            f"each, and a [T, {2 * HEAD_TAIL_LANES}] table"
        )
    assert tokens >= MIN_TOKENS, tokens
    info = pltpu.get_tpu_info()
    vmem_limit = info.vmem_capacity_bytes * 7 // 8
    block = head_block_tokens(
        tokens,
        heads,
        width,
        nope,
        rank,
        q2d.dtype.itemsize,
        vmem_limit,
        info.num_sublanes,
        per_token_extra=2 * rope_tab.shape[1] * rope_tab.dtype.itemsize,
    )
    return pl.pallas_call(
        _head_rope_kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=[
            pl.BlockSpec((block, q2d.shape[1]), lambda i: (i, 0)),
            pl.BlockSpec(
                w_uk_t.shape, lambda i: (0, 0, 0), pipeline_mode=pl.Buffered(1)
            ),
            pl.BlockSpec((block, rope_tab.shape[1]), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, heads, rope), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), q2d.dtype),
            jax.ShapeDtypeStruct((tokens, heads, rope), q2d.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
    )(q2d, w_uk_t, rope_tab)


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


def absorb_q(q_nope: jax.Array, w_uk_t: jax.Array) -> jax.Array:
    """`out[t, h] = q_nope[t, h] @ w_uk_t[h]`.

    Args:
      q_nope: `[T, H, nope]`.
      w_uk_t: `[H, nope, R]`.

    Returns:
      `[T, H, R]` in `q_nope.dtype`.
    """
    tokens, heads, nope = q_nope.shape
    rank = w_uk_t.shape[2]
    if tokens < MIN_TOKENS:
        out = jnp.einsum(
            "thd,hdr->thr", q_nope, w_uk_t, preferred_element_type=jnp.float32
        )
        return out.astype(q_nope.dtype)
    block = min(tokens, MAX_BLOCK_TOKENS)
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
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8,
        ),
    )(q_nope, w_uk_t)


_FUSED_QB_HEAD_GROUP = 8
_FUSED_QB_LANES = 128


def _fused_qb_vmem_bytes(
    block_t: int,
    k_dim: int,
    head_dim: int,
    nope: int,
    rank: int,
    *,
    flat_out: bool = False,
    rope: bool = False,
) -> int:
    """Estimated double-buffered + live VMEM bytes for one `fused_qb_absorb` block
    (`rope`: with its double-buffered f32 rope table rows)."""
    grp = _FUSED_QB_HEAD_GROUP
    grp_cols = grp * head_dim
    pe_lanes = HEAD_TAIL_LANES
    fixed = (
        2 * k_dim * grp_cols  # wqb_ref (fp8)
        + 2 * 8 * grp_cols * 4  # sqb_ref (f32, padded to 8 sublanes)
        + 2 * grp * nope * rank * 2  # wuk_ref (bf16)
    )
    out_mult = 2 if flat_out else 3
    per_tok = (
        2 * k_dim  # qq_ref (fp8)
        + 2 * _FUSED_QB_LANES * 4  # qs_ref (f32)
        + grp_cols * (4 + 2)  # q_f32 + q_g
        + out_mult * grp * rank * 2  # double-buffered o_ref (+ stacked out_g if 3D)
        + out_mult * grp * pe_lanes * 2  # double-buffered pe_ref (+ stacked pe_g if 3D)
        + (rank * 2 if flat_out else 0)  # single-head dot product temporary
        + (2 * 2 * HEAD_TAIL_LANES * 4 if rope else 0)  # rope_ref (f32)
    )
    return fixed + block_t * per_tok


def _fused_qb_block_t(
    tokens: int,
    k_dim: int,
    head_dim: int,
    nope: int,
    rank: int,
    vmem_limit: int,
    *,
    flat_out: bool = False,
    rope: bool = False,
) -> int:
    """Block token height for `fused_qb_absorb`: 512 (flat 2D), 256, or 128 when
    evenly divisible and VMEM fits, else `tokens` directly for smaller buckets."""
    if (
        flat_out
        and tokens >= 512
        and tokens % 512 == 0
        and _fused_qb_vmem_bytes(512, k_dim, head_dim, nope, rank, flat_out=True)
        <= vmem_limit
    ):
        return 512
    if (
        tokens >= 256
        and tokens % 256 == 0
        and _fused_qb_vmem_bytes(
            256, k_dim, head_dim, nope, rank, flat_out=flat_out, rope=rope
        )
        <= vmem_limit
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
    flat_out: bool = False,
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
    check_bt = _fused_qb_block_t(
        tokens, k_dim, head_dim, nope, rank, vmem_limit, flat_out=flat_out
    )
    if check_bt < _FUSED_QB_LANES:
        check_bt = tokens
    elif (
        _fused_qb_vmem_bytes(
            _FUSED_QB_LANES, k_dim, head_dim, nope, rank, flat_out=flat_out
        )
        > vmem_limit
    ):
        return False
    if (
        _fused_qb_vmem_bytes(check_bt, k_dim, head_dim, nope, rank, flat_out=flat_out)
        > vmem_limit
    ):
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
    *,
    flat_out: bool = False,
    rope_tab: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused `q_b_proj` + `absorb_q_head` in one Pallas kernel:
    `absorb_q_head(xla_prequantized_matmul(q_q, q_scale, w_qb, s_qb, bf16), w_uk_t)`
    with the intermediate `[T, H * head_dim]` bf16 tensor kept in VMEM per
    8-head group instead of written to and re-read from HBM. Bit-identical.

    When `flat_out=True`, writes flat 2D outputs `([T, H * rank], [T, H * 128])`
    directly in token-sublane order without in-kernel 3D `einshape("htd->thd")`
    transposes, for direct consumption by flat-Q `sparse_ragged_paged_attention`.

    With `rope_tab` (`absorb_q_rope`'s table, 3-D outputs only) the second
    output is `absorb_q_rope`'s roped q_pe, `[T, H, HEAD_TAIL_LANES // 2]`.
    """
    tokens, k_dim = q_q.shape
    heads, nope, rank = w_uk_t.shape
    head_dim = w_qb.shape[1] // heads
    grp = _FUSED_QB_HEAD_GROUP
    lanes = _FUSED_QB_LANES
    pe_lanes = HEAD_TAIL_LANES
    rope = rope_tab is not None
    if rope and (
        flat_out
        or 2 * (head_dim - nope) != HEAD_TAIL_LANES
        or rope_tab.shape != (tokens, 2 * HEAD_TAIL_LANES)
    ):
        raise ValueError(
            f"fused_qb_absorb: a rope table {rope_tab.shape} needs 3-D outputs, "
            f"{HEAD_TAIL_LANES // 2} rope lanes per head (head_dim {head_dim}, "
            f"nope {nope}) and [T, {2 * HEAD_TAIL_LANES}] rows"
        )
    vmem_limit = (
        64 * 1024 * 1024
        if interpret
        else pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    )
    block_t = _fused_qb_block_t(
        tokens, k_dim, head_dim, nope, rank, vmem_limit, flat_out=flat_out, rope=rope
    )
    q_s_b = jnp.broadcast_to(q_scale.reshape(tokens, 1), (tokens, lanes))
    s_qb_2d = s_qb.reshape(1, heads * head_dim)
    bf16, f32 = jnp.bfloat16, jnp.float32
    suffix = "_flat" if flat_out else "_rope" if rope else ""

    if (
        flat_out
        and not interpret
        and k_dim >= 2048
        and heads >= 64
        and heads % 16 == 0
        and tokens >= 512
        and tokens % 512 == 0
    ):
        vmem_limit_v2 = pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8
        if tokens == 2048:
            v2_grp, v2_bt, v2_hs, v2_st = 16, 512, 8, 256
        elif tokens >= 1024 and tokens % 1024 == 0:
            v2_grp, v2_bt, v2_hs, v2_st = 8, 1024, 8, 512
        else:
            v2_grp, v2_bt, v2_hs, v2_st = 8, 512, 4, 512
        v2_grp_cols = v2_grp * head_dim
        v2_need = (
            2 * v2_bt * k_dim
            + 2 * v2_bt * lanes * 4
            + 2 * k_dim * v2_grp_cols
            + 2 * 8 * v2_grp_cols * 4
            + 2 * v2_grp * nope * rank * 2
            + 2 * v2_bt * (v2_grp * rank + v2_grp * pe_lanes) * 2
            + v2_st * (v2_hs * head_dim) * 6
            + v2_st * rank * 4
        )
        if v2_need <= vmem_limit_v2:
            q_s_2d = q_scale.reshape(tokens, 1).astype(f32)
            s_qb_f32 = s_qb_2d.astype(f32)

            def _kern_flat_v2(qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, o_ref, pe_ref):
                for t0 in range(0, v2_bt, v2_st):
                    ts = pl.ds(t0, v2_st)
                    qq_t = qq_ref[ts, :]
                    qs_t = qs_ref[ts, :]
                    for h0 in range(0, v2_grp, v2_hs):
                        cs = pl.ds(h0 * head_dim, v2_hs * head_dim)
                        q_f32 = jnp.dot(
                            qq_t, wqb_ref[:, cs], preferred_element_type=f32
                        )
                        q_g = (q_f32 * qs_t * sqb_ref[:, cs]).astype(bf16)
                        for dh in range(v2_hs):
                            h = h0 + dh
                            hc = dh * head_dim
                            o_ref[ts, pl.ds(h * rank, rank)] = jnp.dot(
                                q_g[:, hc : hc + nope],
                                wuk_ref[h],
                                preferred_element_type=f32,
                            ).astype(bf16)
                            pe_ref[ts, pl.ds(h * pe_lanes, pe_lanes)] = q_g[
                                :, hc + head_dim - pe_lanes : hc + head_dim
                            ]

            return pl.pallas_call(
                _kern_flat_v2,
                grid=(heads // v2_grp, tokens // v2_bt),
                in_specs=[
                    pl.BlockSpec((v2_bt, k_dim), lambda g, t: (t, 0)),
                    pl.BlockSpec((v2_bt, 1), lambda g, t: (t, 0)),
                    pl.BlockSpec((k_dim, v2_grp_cols), lambda g, t: (0, g)),
                    pl.BlockSpec((1, v2_grp_cols), lambda g, t: (0, g)),
                    pl.BlockSpec((v2_grp, nope, rank), lambda g, t: (g, 0, 0)),
                ],
                out_specs=[
                    pl.BlockSpec((v2_bt, v2_grp * rank), lambda g, t: (t, g)),
                    pl.BlockSpec((v2_bt, v2_grp * pe_lanes), lambda g, t: (t, g)),
                ],
                out_shape=[
                    jax.ShapeDtypeStruct((tokens, heads * rank), bf16),
                    jax.ShapeDtypeStruct((tokens, heads * pe_lanes), bf16),
                ],
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel"),
                    vmem_limit_bytes=vmem_limit_v2,
                ),
                name=f"fused_qb_absorb_t{tokens}_h{heads}{suffix}",
            )(q_q, q_s_2d, w_qb, s_qb_f32, w_uk_t)

    def _kern_3d(qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, *refs):
        *tab_ref, o_ref, pe_ref = refs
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
        if tab_ref:
            c = tab_ref[0][:, :pe_lanes]
            s = tab_ref[0][:, pe_lanes:]
            pe_g = [
                pe
                for h in range(0, grp, 2)
                for pe in _rope_pair(pe_g[h], pe_g[h + 1], c, s)
            ]
        pe_ref[...] = pltpu.einshape("htd->thd", jnp.stack(pe_g))[
            :, :, : pe_ref.shape[2]
        ]

    def _kern_flat(qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, o_ref, pe_ref):
        qs = qs_ref[:, 0:1]
        q_f32 = jnp.dot(qq_ref[...], wqb_ref[...], preferred_element_type=f32)
        q_g = (q_f32 * qs * sqb_ref[...]).astype(bf16)
        for h in range(grp):
            o_ref[:, h * rank : (h + 1) * rank] = jnp.dot(
                q_g[:, h * head_dim : h * head_dim + nope],
                wuk_ref[h],
                preferred_element_type=f32,
            ).astype(bf16)
            pe_ref[:, h * pe_lanes : (h + 1) * pe_lanes] = q_g[
                :, (h + 1) * head_dim - pe_lanes : (h + 1) * head_dim
            ]

    grp_cols = grp * head_dim
    pe_width = pe_lanes // 2 if rope else pe_lanes
    out_specs = (
        [
            pl.BlockSpec((block_t, grp * rank), lambda g, t: (t, g)),
            pl.BlockSpec((block_t, grp * pe_lanes), lambda g, t: (t, g)),
        ]
        if flat_out
        else [
            pl.BlockSpec((block_t, grp, rank), lambda g, t: (t, g, 0)),
            pl.BlockSpec((block_t, grp, pe_width), lambda g, t: (t, g, 0)),
        ]
    )
    out_shape = (
        [
            jax.ShapeDtypeStruct((tokens, heads * rank), bf16),
            jax.ShapeDtypeStruct((tokens, heads * pe_lanes), bf16),
        ]
        if flat_out
        else [
            jax.ShapeDtypeStruct((tokens, heads, rank), bf16),
            jax.ShapeDtypeStruct((tokens, heads, pe_width), bf16),
        ]
    )
    interpret_kw: dict[str, Any] = (
        {"interpret": pltpu.InterpretParams(detect_races=True)} if interpret else {}
    )
    rope_spec = [pl.BlockSpec((block_t, 2 * pe_lanes), lambda g, t: (t, 0))]
    return pl.pallas_call(
        _kern_flat if flat_out else _kern_3d,
        grid=(heads // grp, tokens // block_t),
        in_specs=[
            pl.BlockSpec((block_t, k_dim), lambda g, t: (t, 0)),
            pl.BlockSpec((block_t, lanes), lambda g, t: (t, 0)),
            pl.BlockSpec((k_dim, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((1, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((grp, nope, rank), lambda g, t: (g, 0, 0)),
            *(rope_spec if rope else []),
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=None if interpret else vmem_limit,
        ),
        **interpret_kw,
        name=f"fused_qb_absorb_t{tokens}_h{heads}{suffix}",
    )(q_q, q_s_b, w_qb, s_qb_2d, w_uk_t, *([rope_tab] if rope else []))


# Free barrier collective ID (distinct from small_collectives / moe_tp_decode).
COLLECTIVE_ID_CHIP_PAIRS = 29
_PAIRS_HEAD_GROUP = 8


def can_use_fused_qb_absorb_chip_pairs(
    q_in: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    *,
    num_cores: int,
    prequant: bool,
    q_scale: jax.Array | None = None,
    max_tokens: int = 128,
) -> bool:
    """Whether 2-way intra-chip head-sharded `fused_qb_absorb_chip_pairs` serves
    these shapes and dtypes."""
    if num_cores < 2 or num_cores % 2 != 0:
        return False
    if q_in.ndim != 2 or w_qb.ndim != 2 or s_qb.ndim not in (1, 2) or w_uk_t.ndim != 3:
        return False
    tokens, k_dim = q_in.shape
    heads, nope, rank = w_uk_t.shape
    if tokens <= 0 or tokens > max_tokens:
        return False
    if prequant:
        if tokens % 16 != 0 or q_in.dtype != jnp.float8_e4m3fn:
            return False
        if (
            q_scale is None
            or q_scale.dtype != jnp.float32
            or q_scale.shape not in ((tokens,), (tokens, 1), (tokens, _FUSED_QB_LANES))
        ):
            return False
    else:
        if tokens % 8 != 0 or q_in.dtype != jnp.bfloat16:
            return False
    if k_dim <= 0 or k_dim % _FUSED_QB_LANES != 0:
        return False
    if heads < 2 * _PAIRS_HEAD_GROUP or heads % (2 * _PAIRS_HEAD_GROUP) != 0:
        return False
    if w_qb.shape[0] != k_dim or w_qb.shape[1] % heads != 0:
        return False
    head_dim = w_qb.shape[1] // heads
    if head_dim < max(nope, HEAD_TAIL_LANES) or head_dim % _FUSED_QB_LANES != 0:
        return False
    if rank <= 0 or rank % _FUSED_QB_LANES != 0:
        return False
    if w_qb.dtype != jnp.float8_e4m3fn:
        return False
    if (
        s_qb.shape not in ((heads * head_dim,), (1, heads * head_dim))
        or s_qb.dtype != jnp.float32
    ):
        return False
    if w_uk_t.dtype != jnp.bfloat16:
        return False
    try:
        info = pltpu.get_tpu_info()
    except ValueError:
        return False
    vmem_limit = info.vmem_capacity_bytes * 3 // 4
    wqb_ring = 2 * k_dim * _PAIRS_HEAD_GROUP * head_dim
    wuk_ring = 2 * _PAIRS_HEAD_GROUP * nope * rank * 2
    out_bytes = tokens * heads * (rank + HEAD_TAIL_LANES) * 2
    swap_bytes = 2 * tokens * (heads // 2) * (rank + HEAD_TAIL_LANES) * 2
    in_bytes = (
        tokens * k_dim + tokens * _FUSED_QB_LANES * 4
        if prequant
        else 2 * tokens * k_dim * 2 + tokens * 4
    )
    need = wqb_ring + wuk_ring + out_bytes + swap_bytes + in_bytes + 512 * 1024
    if need > vmem_limit:
        return False
    if prequant:
        return info.num_cores == 1 and info.is_matmul_supported(
            jnp.float8_e4m3fn, jnp.float8_e4m3fn
        )
    return info.num_cores == 1


def _qb_pairs_kernel(
    rank_ref,
    *all_refs,
    axis: str,
    lane_axis: str | None,
    heads: int,
    head_dim: int,
    nope: int,
    rank: int,
    prequant: bool,
):
    mesh_type = pl.DeviceIdType.MESH
    grp = _PAIRS_HEAD_GROUP
    pe_lanes = HEAD_TAIL_LANES
    grp_cols = grp * head_dim
    n_chunks = heads // (2 * grp)
    bf16, f32 = jnp.bfloat16, jnp.float32

    refs = all_refs
    my_lane = jnp.int32(0) if lane_axis is not None else None

    if prequant:
        (
            qq_ref,
            qs_ref,
            wqb_hbm,
            sqb_ref,
            wuk_hbm,
            o_ref,
            pe_ref,
            wqb_buf,
            wuk_buf,
            wqb_sem,
            wuk_sem,
            send_buf,
            recv_buf,
            send_sem,
            recv_sem,
        ) = refs
        qc_ref = xq_v = xs_v = None
    else:
        (
            qc_ref,
            wqb_hbm,
            sqb_ref,
            wuk_hbm,
            o_ref,
            pe_ref,
            wqb_buf,
            wuk_buf,
            wqb_sem,
            wuk_sem,
            send_buf,
            recv_buf,
            send_sem,
            recv_sem,
            xq_v,
            xs_v,
        ) = refs
        qq_ref = qs_ref = None

    me = rank_ref[0]
    parity = jax.lax.rem(me, 2)
    mate = jax.lax.bitwise_xor(me, 1)
    bsem = pltpu.get_barrier_semaphore()

    def peer_id(j) -> dict[str | tuple[str, ...], Any]:
        if lane_axis is not None:
            return {lane_axis: my_lane, axis: jnp.int32(j)}
        return {axis: jnp.int32(j)}

    def start_wqb(c: int):
        slot = c % 2

        @pl.when(parity == 0)
        def _():
            pltpu.make_async_copy(
                wqb_hbm.at[:, pl.ds(c * grp_cols, grp_cols)],
                wqb_buf.at[slot],
                wqb_sem.at[slot],
            ).start()

        @pl.when(parity == 1)
        def _():
            c1 = c + n_chunks
            pltpu.make_async_copy(
                wqb_hbm.at[:, pl.ds(c1 * grp_cols, grp_cols)],
                wqb_buf.at[slot],
                wqb_sem.at[slot],
            ).start()

    def start_wuk(c: int):
        slot = c % 2

        @pl.when(parity == 0)
        def _():
            pltpu.make_async_copy(
                wuk_hbm.at[pl.ds(c * grp, grp), :, :],
                wuk_buf.at[slot],
                wuk_sem.at[slot],
            ).start()

        @pl.when(parity == 1)
        def _():
            c1 = c + n_chunks
            pltpu.make_async_copy(
                wuk_hbm.at[pl.ds(c1 * grp, grp), :, :],
                wuk_buf.at[slot],
                wuk_sem.at[slot],
            ).start()

    def wait_wqb(c: int):
        slot = c % 2
        pltpu.make_async_copy(
            wqb_buf.at[slot], wqb_buf.at[slot], wqb_sem.at[slot]
        ).wait()

    def wait_wuk(c: int):
        slot = c % 2
        pltpu.make_async_copy(
            wuk_buf.at[slot], wuk_buf.at[slot], wuk_sem.at[slot]
        ).wait()

    # Prime double-buffered weight rings and mate-only entry barrier (0 ICI).
    start_wqb(0)
    start_wuk(0)
    if n_chunks > 1:
        start_wqb(1)
        start_wuk(1)
    pl.semaphore_signal(bsem, 1, device_id=peer_id(me), device_id_type=mesh_type)
    pl.semaphore_signal(bsem, 1, device_id=peer_id(mate), device_id_type=mesh_type)

    if prequant:
        assert qq_ref is not None and qs_ref is not None
        q_act = qq_ref[...]
        q_s = qs_ref[:, 0:1]
    else:
        assert qc_ref is not None and xq_v is not None and xs_v is not None
        x = qc_ref[...]
        q_max = float(jnp.finfo(wqb_buf.dtype).max)
        scale = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(f32) * jnp.float32(
            1.0 / q_max
        )
        scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
        x_q = jnp.clip(
            x.astype(f32) * (jnp.float32(1.0) / scale), -q_max, q_max
        ).astype(wqb_buf.dtype)
        xq_v[...] = x_q.astype(bf16)
        xs_v[...] = scale
        q_act = xq_v[...]
        q_s = xs_v[...]

    dn = (((1,), (0,)), ((), ()))
    half_heads = heads // 2

    # Stream 8-head chunks: split w_qb / w_uk waits so w_qb[c+2] starts under
    # w_uk[c] compute, and push each finished 8-head chunk on-chip immediately.
    for c in range(n_chunks):
        slot = c % 2
        wait_wqb(c)
        if prequant:
            q_f32 = jnp.dot(q_act, wqb_buf[slot], preferred_element_type=f32)
        else:
            q_f32 = jax.lax.dot_general(
                q_act, wqb_buf[slot], dn, preferred_element_type=f32
            )
        if c + 2 < n_chunks:
            start_wqb(c + 2)
        s_g = jnp.where(
            parity == 0,
            sqb_ref[:, pl.ds(c * grp_cols, grp_cols)],
            sqb_ref[:, pl.ds((c + n_chunks) * grp_cols, grp_cols)],
        )
        q_g = (q_f32 * q_s * s_g).astype(bf16)
        wait_wuk(c)
        out_g = [
            jnp.dot(
                q_g[:, h * head_dim : h * head_dim + nope],
                wuk_buf[slot, h],
                preferred_element_type=f32,
            ).astype(bf16)
            for h in range(grp)
        ]
        if c + 2 < n_chunks:
            start_wuk(c + 2)
        pe_g = [
            q_g[:, (h + 1) * head_dim - pe_lanes : (h + 1) * head_dim]
            for h in range(grp)
        ]
        o_c = pltpu.einshape("htd->thd", jnp.stack(out_g))
        pe_c = pltpu.einshape("htd->thd", jnp.stack(pe_g))
        send_buf[c, :, :, pl.ds(0, rank)] = o_c
        send_buf[c, :, :, pl.ds(rank, pe_lanes)] = pe_c
        if c == 0:
            pl.semaphore_wait(bsem, 2)
        pltpu.make_async_remote_copy(
            src_ref=send_buf.at[c],
            dst_ref=recv_buf.at[c],
            send_sem=send_sem,
            recv_sem=recv_sem.at[c],
            device_id=peer_id(mate),
            device_id_type=mesh_type,
        ).start()

        @pl.when(parity == 0)
        def _(c=c, o_c=o_c, pe_c=pe_c):
            o_ref[:, pl.ds(c * grp, grp), :] = o_c
            pe_ref[:, pl.ds(c * grp, grp), :] = pe_c

        @pl.when(parity == 1)
        def _(c=c, o_c=o_c, pe_c=pe_c):
            o_ref[:, pl.ds(half_heads + c * grp, grp), :] = o_c
            pe_ref[:, pl.ds(half_heads + c * grp, grp), :] = pe_c

    for c in range(n_chunks):
        pltpu.make_async_copy(recv_buf.at[c], recv_buf.at[c], recv_sem.at[c]).wait()
        r_o = recv_buf[c, :, :, pl.ds(0, rank)]
        r_pe = recv_buf[c, :, :, pl.ds(rank, pe_lanes)]

        @pl.when(parity == 0)
        def _(c=c, r_o=r_o, r_pe=r_pe):
            o_ref[:, pl.ds(half_heads + c * grp, grp), :] = r_o
            pe_ref[:, pl.ds(half_heads + c * grp, grp), :] = r_pe

        @pl.when(parity == 1)
        def _(c=c, r_o=r_o, r_pe=r_pe):
            o_ref[:, pl.ds(c * grp, grp), :] = r_o
            pe_ref[:, pl.ds(c * grp, grp), :] = r_pe

    pltpu.make_async_copy(send_buf, send_buf, send_sem).wait()


@functools.cache
def _build_qb_pairs(
    tokens: int,
    k_dim: int,
    heads: int,
    head_dim: int,
    nope: int,
    rank: int,
    w_dtype,
    axis: str,
    lane_axis: str | None,
    prequant: bool,
):
    grp = _PAIRS_HEAD_GROUP
    pe_lanes = HEAD_TAIL_LANES
    n_chunks = heads // (2 * grp)
    bf16 = jnp.bfloat16
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Tight VMEM budget so XLA keeps q/q_pe and prefetches live around the 57 calls.
    w_bytes = 2 * k_dim * grp * head_dim * jnp.dtype(w_dtype).itemsize
    wk_bytes = 2 * grp * nope * rank * 2
    out_bytes = tokens * heads * (rank + pe_lanes) * 2
    comm_bytes = 2 * n_chunks * tokens * grp * (rank + pe_lanes) * 2
    misc_bytes = tokens * (k_dim * 4 + 2048) + heads * head_dim * 32
    est_vmem = (
        w_bytes + wk_bytes + out_bytes + comm_bytes + misc_bytes + 6 * 1024 * 1024
    )
    align = 2 * 1024 * 1024
    max_vmem = pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    vmem_limit = min(
        max_vmem,
        max(22 * 1024 * 1024, ((est_vmem + align - 1) // align) * align),
    )
    scratch = [
        pltpu.VMEM((2, k_dim, grp * head_dim), w_dtype),
        pltpu.VMEM((2, grp, nope, rank), bf16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((n_chunks, tokens, grp, rank + pe_lanes), bf16),
        pltpu.VMEM((n_chunks, tokens, grp, rank + pe_lanes), bf16),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((n_chunks,)),
    ]
    if prequant:
        in_specs = [vmem, vmem, hbm, vmem, hbm]
    else:
        in_specs = [vmem, hbm, vmem, hbm]
        scratch += [
            pltpu.VMEM((tokens, k_dim), bf16),
            pltpu.VMEM((tokens, 1), jnp.float32),
        ]
    kern = functools.partial(
        _qb_pairs_kernel,
        axis=axis,
        lane_axis=lane_axis,
        heads=heads,
        head_dim=head_dim,
        nope=nope,
        rank=rank,
        prequant=prequant,
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=in_specs,
        out_specs=[vmem, vmem],
        scratch_shapes=scratch,
    )
    mode_tag = "pq" if prequant else "bf16"
    return pl.pallas_call(
        kern,
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), bf16),
            jax.ShapeDtypeStruct((tokens, heads, pe_lanes), bf16),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID_CHIP_PAIRS,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"fused_qb_absorb_pairs_{mode_tag}_t{tokens}_h{heads}",
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_qb_pairs_pq(call, rank, q_q, q_s_b, w_qb, s_qb_2d, w_uk_t):
    return call(
        rank,
        q_q,
        q_s_b,
        pltpu.with_memory_space_constraint(w_qb, pltpu.HBM),
        s_qb_2d,
        pltpu.with_memory_space_constraint(w_uk_t, pltpu.HBM),
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_qb_pairs_bf16(call, rank, q_c, w_qb, s_qb_2d, w_uk_t):
    return call(
        rank,
        q_c,
        pltpu.with_memory_space_constraint(w_qb, pltpu.HBM),
        s_qb_2d,
        pltpu.with_memory_space_constraint(w_uk_t, pltpu.HBM),
    )


def fused_qb_absorb_chip_pairs(
    q_in: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    rank: jax.Array,
    *,
    num_cores: int,
    axis: str,
    lane_axis: str | None = None,
    lane: jax.Array | None = None,
    q_scale: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """2-way intra-chip head-sharded `fused_qb_absorb` with zero ICI traffic.

    Adjacent ranks `(2c, 2c + 1)` on the same physical TPU chip hold identical
    replicated `q_in`, `w_qb`, `s_qb`, and `w_uk_t`. Each core streams only half
    the heads of `w_qb` and `w_uk_t` from HBM and exchanges finished 16-head
    blocks with its on-chip mate over VMEM DMA.
    """
    if lane is not None:
        raise NotImplementedError("per-lane chip-pairs q_b absorb is not supported")
    prequant = q_scale is not None
    tokens, k_dim = q_in.shape
    heads, nope, rank_dim = w_uk_t.shape
    head_dim = w_qb.shape[1] // heads
    if not can_use_fused_qb_absorb_chip_pairs(
        q_in,
        w_qb,
        s_qb,
        w_uk_t,
        num_cores=num_cores,
        prequant=prequant,
        q_scale=q_scale,
    ):
        raise ValueError(
            f"fused_qb_absorb_chip_pairs unsupported: q={q_in.shape}/{q_in.dtype}, "
            f"w_qb={w_qb.shape}, w_uk_t={w_uk_t.shape}, num_cores={num_cores}, "
            f"prequant={prequant}"
        )
    call = _build_qb_pairs(
        tokens,
        k_dim,
        heads,
        head_dim,
        nope,
        rank_dim,
        w_qb.dtype,
        axis,
        lane_axis,
        prequant,
    )
    s_qb_2d = (
        s_qb
        if (s_qb.ndim == 2 and s_qb.dtype == jnp.float32)
        else s_qb.reshape(1, heads * head_dim).astype(jnp.float32)
    )
    rank_i32 = rank.reshape(1).astype(jnp.int32)
    if prequant:
        assert q_scale is not None
        q_s_b = (
            q_scale
            if (
                q_scale.ndim == 2
                and q_scale.shape == (tokens, _FUSED_QB_LANES)
                and q_scale.dtype == jnp.float32
            )
            else jnp.broadcast_to(
                q_scale.astype(jnp.float32).reshape(tokens, 1),
                (tokens, _FUSED_QB_LANES),
            )
        )
        return _call_qb_pairs_pq(call, rank_i32, q_in, q_s_b, w_qb, s_qb_2d, w_uk_t)
    return _call_qb_pairs_bf16(call, rank_i32, q_in, w_qb, s_qb_2d, w_uk_t)


# TPU_DECODE_QB_PAIRS_PAD_ROWS (default off). The bf16 path of
# `fused_qb_absorb_chip_pairs` takes token counts that are multiples of 8 only, so
# a 4- or 5-row decode bucket (the batch-1 K3 / K4 verify) never reaches it. These
# helpers pad such a bucket with zero rows to the next multiple of 8, run the
# kernel, and keep the first `tokens` rows. A row of the output depends only on
# the same row of `q_in` (the projection and the absorb are per token), so the
# kept rows are what the kernel computes for those rows.
QB_PAIRS_ROW_ALIGN = 8
QB_PAIRS_PAD_MIN_TOKENS = 4


def qb_pairs_pad_rows(tokens: int) -> int:
    """The row count the padded chip-pairs call runs the kernel at: `tokens`
    rounded up to a multiple of `QB_PAIRS_ROW_ALIGN`."""
    return -(-tokens // QB_PAIRS_ROW_ALIGN) * QB_PAIRS_ROW_ALIGN


def pad_rows_for_qb_pairs(q_in: jax.Array) -> jax.Array:
    """`q_in` [T, K] with zero rows appended up to `qb_pairs_pad_rows(T)`."""
    tokens = q_in.shape[0]
    padded = qb_pairs_pad_rows(tokens)
    if padded == tokens:
        return q_in
    return jnp.pad(q_in, ((0, padded - tokens), (0, 0)))


def qb_pairs_decode_min_tokens(min_tokens: int) -> int:
    """The effective TPU_DECODE_FUSED_QB_ABSORB_MIN_TOKENS with
    TPU_DECODE_QB_PAIRS_PAD_ROWS on:
    lowered to `QB_PAIRS_PAD_MIN_TOKENS` (edge 2) so the 4-row bucket enters the
    decode pairs branch; 0 (feature off) stays 0."""
    if min_tokens <= 0:
        return min_tokens
    return min(min_tokens, QB_PAIRS_PAD_MIN_TOKENS)


def fused_qb_absorb_chip_pairs_padded(
    q_in: jax.Array,
    w_qb: jax.Array,
    s_qb: jax.Array,
    w_uk_t: jax.Array,
    rank: jax.Array,
    *,
    num_cores: int,
    axis: str,
    lane_axis: str | None = None,
    lane: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """bf16 `fused_qb_absorb_chip_pairs` for any token count up to the kernel's
    cap: pads `q_in` to a multiple of 8 rows and returns the first T rows of
    (absorbed q_nope, q_pe)."""
    tokens = q_in.shape[0]
    ql_nope, q_pe = fused_qb_absorb_chip_pairs(
        pad_rows_for_qb_pairs(q_in),
        w_qb,
        s_qb,
        w_uk_t,
        rank,
        num_cores=num_cores,
        axis=axis,
        lane_axis=lane_axis,
        lane=lane,
    )
    return ql_nope[:tokens], q_pe[:tokens]


# TPU_INDEXER_OVERLAP_QB_PAIRS (default off). On the layers
# that run their own sparse-indexer top-k, TPU_INDEXER_OVERLAP_QB_ABSORB pins the
# MLA q_b projection under the local SparseCore top-k as `overlap_fn`, and that
# q_b is replicated: every core streams the whole fp8 weight through
# `fp8_skinny`. Here the same q_b runs 2-way across each chip's two TensorCores:
# each core streams half of the weight's columns through fp8_skinny's own tiles
# and the halves are exchanged over on-chip remote DMA, so both cores return the
# full, identical q. Per output column the arithmetic is fp8_skinny's (the same
# activation quantization, the same [rows, K] x [K, tile] bf16 x fp8 dot with f32
# accumulation, the same `y * x_scale * w_scale` and bf16 cast). Rows 4 / 5 are
# zero-padded to 8 (a row's q depends on that row only) and cut back.
COLLECTIVE_ID_QBOVL_PAIRS = 27
QBOVL_PAIRS_ROWS = (4, 5, 8, 16)
QBOVL_PAIRS_ROW_ALIGN = 8
QBOVL_PAIRS_MODES = ("pallas", "pallas_hbm")
_QBOVL_PAIRS_LOGGED: set = set()


def _qbovl_pairs_log(msg: str) -> None:
    """Logs `msg` once per process (the served engagement probe)."""
    if msg in _QBOVL_PAIRS_LOGGED:
        return
    _QBOVL_PAIRS_LOGGED.add(msg)
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(msg)


def _qbovl_pairs_vmem_bytes(m: int, k_dim: int, n: int, t: int, nbuf: int) -> int:
    """Scoped VMEM of `_build_qbovl_pairs`: bf16 rows padded to 16 sublanes, the
    [1, n] f32 scale to 8, blocked operands double-buffered."""
    rows16 = -(-m // 16) * 16
    rows8 = -(-m // 8) * 8
    n_tiles = n // (2 * t)
    return (
        2 * rows16 * k_dim * 2  # x block
        + 2 * 8 * n * 4  # per-column weight scale block
        + 2 * rows16 * n * 2  # q block
        + rows16 * k_dim * 2  # x_q held as bf16
        + rows8 * 128 * 4  # x scale
        + nbuf * k_dim * t  # this core's fp8 weight ring
        + 2 * n_tiles * rows16 * t * 2  # own half sent, mate's half received
    )


def qbovl_pairs_refusal(x, w_q, w_s, *, num_cores: int, config=None) -> str | None:
    """None when `qb_proj_chip_pairs` serves `(x, w_q, w_s)` with today's
    fp8_skinny q_b arithmetic, else the reason it does not. Never raises."""
    try:
        from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny

        if num_cores < 2 or num_cores % 2 != 0:
            return f"world {num_cores} (needs an even DCP world)"
        if x.ndim != 2 or x.dtype != jnp.bfloat16:
            return f"activation {x.dtype}{tuple(x.shape)} (bf16 [rows, k] only)"
        rows, k_dim = x.shape
        if rows not in QBOVL_PAIRS_ROWS:
            return f"rows {rows} (serves {', '.join(map(str, QBOVL_PAIRS_ROWS))})"
        if (
            w_q.ndim != 2
            or w_q.shape[0] != k_dim
            or w_q.dtype != jnp.float8_e4m3fn
            or tuple(w_s.shape) != (w_q.shape[1],)
        ):
            return f"weight {w_q.dtype}{tuple(w_q.shape)} scale {tuple(w_s.shape)}"
        n = w_q.shape[1]
        if config is None:
            if not fp8_skinny.supports(rows, w_q, w_s):
                return f"today's q_b is not fp8_skinny at {tuple(w_q.shape)}"
            config = fp8_skinny.pick_config(k_dim, n)
        split, t, nbuf = config
        if split != "n" or n % (2 * t) != 0:
            return f"fp8_skinny config {tuple(config)} does not halve N in whole tiles"
        try:
            info = pltpu.get_tpu_info()
        except Exception as e:
            return f"no TPU info ({type(e).__name__})"
        if info.num_cores != 1:
            return f"{info.num_cores} TensorCores per device (needs 1)"
        m = -(-rows // QBOVL_PAIRS_ROW_ALIGN) * QBOVL_PAIRS_ROW_ALIGN
        nbuf = max(1, min(nbuf, n // (2 * t)))
        need = _qbovl_pairs_vmem_bytes(m, k_dim, n, t, nbuf)
        if need > info.vmem_capacity_bytes * 3 // 4:
            return f"VMEM {need} B over 3/4 of {info.vmem_capacity_bytes} B"
        return None
    except Exception as e:
        return f"check raised {type(e).__name__}: {e}"


def _qbovl_pairs_kernel(
    rank_ref,
    *all_refs,
    axis: str,
    lane_axis: str | None,
    has_lane: bool,
    t: int,
    n_tiles: int,
    nbuf: int,
    q_dtype,
):
    # n_tiles: tiles of `t` columns in ONE core's half. The core with DCP rank
    # parity c computes columns [c * n_tiles * t, (c + 1) * n_tiles * t).
    mesh_type = pl.DeviceIdType.MESH
    if has_lane:
        lane_ref, *refs = all_refs
        my_lane = lane_ref[0]
    else:
        refs = all_refs
        my_lane = jnp.int32(0)
    (
        x_ref,
        ws_ref,
        w_hbm,
        o_ref,
        xq_ref,
        xs_ref,
        wbuf,
        sem,
        send_buf,
        recv_buf,
        send_sem,
        recv_sem,
    ) = refs

    me = rank_ref[0]
    parity = jax.lax.rem(me, 2)
    mate = jax.lax.bitwise_xor(me, 1)
    bsem = pltpu.get_barrier_semaphore()

    def peer_id(j):
        if lane_axis is not None:
            return {lane_axis: my_lane, axis: j}
        return {axis: j}

    def w_cols(half, j):
        return pl.ds((half * n_tiles + j) * t, t)

    def out_cols(half, j):
        return w_cols(half, j)

    def copy_start(j):
        slot = j % nbuf

        @pl.when(parity == 0)
        def _():
            pltpu.make_async_copy(
                w_hbm.at[:, w_cols(0, j)], wbuf.at[slot], sem.at[slot]
            ).start()

        @pl.when(parity == 1)
        def _():
            pltpu.make_async_copy(
                w_hbm.at[:, w_cols(1, j)], wbuf.at[slot], sem.at[slot]
            ).start()

    def copy_wait(j):
        slot = j % nbuf
        pltpu.make_async_copy(wbuf.at[slot], wbuf.at[slot], sem.at[slot]).wait()

    for j in range(min(nbuf, n_tiles)):
        copy_start(j)
    # Mate-only entry barrier (as fused_qb_absorb_chip_pairs): no remote write
    # lands in a core's VMEM before that core is inside this call.
    pl.semaphore_signal(bsem, 1, device_id=peer_id(me), device_id_type=mesh_type)
    pl.semaphore_signal(bsem, 1, device_id=peer_id(mate), device_id_type=mesh_type)

    # fp8_skinny's activation quantization, verbatim.
    q_max = float(jnp.finfo(q_dtype).max)
    x = x_ref[...]
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(
        jnp.float32
    ) * jnp.float32(1.0 / q_max)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    x_q = jnp.clip(
        x.astype(jnp.float32) * (jnp.float32(1.0) / scale), -q_max, q_max
    ).astype(q_dtype)
    xq_ref[...] = x_q.astype(xq_ref.dtype)
    xs_ref[...] = scale

    dn = (((1,), (0,)), ((), ()))
    for j in range(n_tiles):
        slot = j % nbuf
        copy_wait(j)
        y = jax.lax.dot_general(
            xq_ref[...], wbuf[slot], dn, preferred_element_type=jnp.float32
        )
        s_j = jnp.where(parity == 0, ws_ref[:, w_cols(0, j)], ws_ref[:, w_cols(1, j)])
        q_j = (y * xs_ref[...] * s_j).astype(o_ref.dtype)
        if j + nbuf < n_tiles:
            copy_start(j + nbuf)
        send_buf[j] = q_j
        if j == 0:
            pl.semaphore_wait(bsem, 2)
        pltpu.make_async_remote_copy(
            src_ref=send_buf.at[j],
            dst_ref=recv_buf.at[j],
            send_sem=send_sem.at[j],
            recv_sem=recv_sem.at[j],
            device_id=peer_id(mate),
            device_id_type=mesh_type,
        ).start()

        @pl.when(parity == 0)
        def _(j=j, q_j=q_j):
            o_ref[:, out_cols(0, j)] = q_j

        @pl.when(parity == 1)
        def _(j=j, q_j=q_j):
            o_ref[:, out_cols(1, j)] = q_j

    for j in range(n_tiles):
        pltpu.make_async_copy(recv_buf.at[j], recv_buf.at[j], recv_sem.at[j]).wait()
        r_j = recv_buf[j]

        @pl.when(parity == 0)
        def _(j=j, r_j=r_j):
            o_ref[:, out_cols(1, j)] = r_j

        @pl.when(parity == 1)
        def _(j=j, r_j=r_j):
            o_ref[:, out_cols(0, j)] = r_j

    for j in range(n_tiles):
        pltpu.make_async_copy(send_buf.at[j], send_buf.at[j], send_sem.at[j]).wait()


@functools.cache
def _build_qbovl_pairs(
    m: int,
    k_dim: int,
    n: int,
    w_dtype,
    t: int,
    nbuf: int,
    axis: str,
    lane_axis: str | None,
    has_lane: bool,
):
    n_tiles = n // (2 * t)
    nbuf = max(1, min(nbuf, n_tiles))
    align = 2 * 1024 * 1024
    est = _qbovl_pairs_vmem_bytes(m, k_dim, n, t, nbuf)
    max_vmem = pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    vmem_limit = min(max_vmem, max(16 * 1024 * 1024, -(-est // align) * align + align))
    kern = functools.partial(
        _qbovl_pairs_kernel,
        axis=axis,
        lane_axis=lane_axis,
        has_lane=has_lane,
        t=t,
        n_tiles=n_tiles,
        nbuf=nbuf,
        q_dtype=w_dtype,
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2 if has_lane else 1,
        grid=(1,),
        in_specs=[
            pl.BlockSpec((m, k_dim), lambda g, *_: (0, 0)),
            pl.BlockSpec((1, n), lambda g, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((m, n), lambda g, *_: (0, 0)),
        scratch_shapes=[
            pltpu.VMEM((m, k_dim), jnp.bfloat16),
            pltpu.VMEM((m, 1), jnp.float32),
            pltpu.VMEM((nbuf, k_dim, t), w_dtype),
            pltpu.SemaphoreType.DMA((nbuf,)),
            pltpu.VMEM((n_tiles, m, t), jnp.bfloat16),
            pltpu.VMEM((n_tiles, m, t), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((n_tiles,)),
            pltpu.SemaphoreType.DMA((n_tiles,)),
        ],
    )
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=COLLECTIVE_ID_QBOVL_PAIRS,
            vmem_limit_bytes=int(vmem_limit),
        ),
        name=f"qb_proj_pairs_m{m}_k{k_dim}_n{n}_t{t}_b{nbuf}",
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _call_qbovl_pairs(call, rank, x, w_s2, w_q):
    return call(rank, x, w_s2, pltpu.with_memory_space_constraint(w_q, pltpu.HBM))


@functools.partial(jax.jit, static_argnums=(0,))
def _call_qbovl_pairs_lane(call, rank, lane, x, w_s2, w_q):
    return call(rank, lane, x, w_s2, pltpu.with_memory_space_constraint(w_q, pltpu.HBM))


def qb_proj_chip_pairs(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    lane_axis: str | None = None,
    lane: jax.Array | None = None,
    config: tuple[str, int, int] | None = None,
) -> jax.Array:
    """fp8_skinny's q_b `x [rows, k] bf16 x w_q [k, n] fp8 * w_s [n]` -> bf16
    [rows, n] on a chip's two cores, each streaming half of the columns. Call
    inside a shard_map over `axis` (`rank`: this core's DCP index, i32 [1];
    `lane`: its index on `lane_axis`), only where `qbovl_pairs_refusal` is None.
    `config` (tests): the fp8_skinny (split, tile, nbuf) to mirror."""
    from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny

    rows, k_dim = x.shape
    n = w_q.shape[1]
    _, t, nbuf = config or fp8_skinny.pick_config(k_dim, n)
    m = -(-rows // QBOVL_PAIRS_ROW_ALIGN) * QBOVL_PAIRS_ROW_ALIGN
    x_in = x if m == rows else jnp.pad(x, ((0, m - rows), (0, 0)))
    call = _build_qbovl_pairs(
        m, k_dim, n, w_q.dtype, t, nbuf, axis, lane_axis, lane is not None
    )
    w_s2 = w_s.reshape(1, n).astype(jnp.float32)
    rank_i32 = rank.reshape(1).astype(jnp.int32)
    if lane is not None:
        lane_i32 = lane.reshape(1).astype(jnp.int32)
        q = _call_qbovl_pairs_lane(call, rank_i32, lane_i32, x_in, w_s2, w_q)
    else:
        q = _call_qbovl_pairs(call, rank_i32, x_in, w_s2, w_q)
    return q if m == rows else q[:rows]


def qbovl_pairs_plan(
    today_fn, *, qb_mode: str, mesh, axis: str, num_cores: int, chip_pairs_ok: bool
):
    """`(overlap_fn, plan)` for `_build_streamidx_dcp_qb_absorb_op`: with the
    flag on and the op's mode / mesh served, an `overlap_fn` that runs
    `qb_proj_chip_pairs` when `qbovl_pairs_operands` appended this core's rank
    (and lane) to today's `(x, w_q, w_s)`, and `today_fn` when it did not.
    Otherwise `today_fn` itself. `plan` (None with the flag off) carries the
    refusal reason, logged when the op is traced."""
    from vllm_torchtpu import envs

    if not envs.TPU_INDEXER_OVERLAP_QB_PAIRS:
        return today_fn, None
    plan = {
        "reason": None,
        "mode": qb_mode,
        "num_cores": int(num_cores),
        "lane_axis": None,
        "multi_lane": False,
    }
    try:
        lane_axes = tuple(a for a in mesh.axis_names if a != axis)
        if len(lane_axes) > 1:
            plan["reason"] = (
                f"mesh axes {tuple(mesh.axis_names)}: more than one beside {axis}"
            )
        else:
            if lane_axes:
                plan["lane_axis"] = lane_axes[0]
                plan["multi_lane"] = int(mesh.shape[lane_axes[0]]) > 1
            if qb_mode not in QBOVL_PAIRS_MODES:
                plan["reason"] = (
                    f"mode {qb_mode} (serves {' / '.join(QBOVL_PAIRS_MODES)})"
                )
            elif (
                num_cores < 2
                or num_cores % 2 != 0
                or int(mesh.shape[axis]) != num_cores
            ):
                plan["reason"] = (
                    f"world {num_cores}, mesh {axis} size {int(mesh.shape[axis])}"
                )
            elif not chip_pairs_ok:
                plan["reason"] = "DCP ranks (2c, 2c + 1) do not share a chip"
    except Exception as e:
        plan["reason"] = f"plan raised {type(e).__name__}: {e}"
    if plan["reason"] is not None:
        return today_fn, plan
    lane_axis = plan["lane_axis"]

    def _qbovl_pairs_overlap(x, w_q, w_s, *rank_lane):
        if not rank_lane:
            return today_fn(x, w_q, w_s)
        lane = rank_lane[1] if len(rank_lane) > 1 else None
        return qb_proj_chip_pairs(
            x, w_q, w_s, rank_lane[0], axis=axis, lane_axis=lane_axis, lane=lane
        )

    return _qbovl_pairs_overlap, plan


def qbovl_pairs_operands(plan, ov_args, rank, lane, *, sharded):
    """`(overlap_args, overlap_in_specs)` for `streamindex_topk_dcp`: today's
    `(x, w_q, w_s)` plus this core's DCP rank (and lane) as `sharded` operands
    when the chip-pairs q_b serves this bucket, else `(ov_args, None)`, so
    today's q_b runs. Logs the engagement probe once. Never raises."""
    if plan is None:
        return ov_args, None
    try:
        reason = plan["reason"]
        if reason is None and len(ov_args) != 3:
            reason = f"{len(ov_args)} q_b operands (x, w_q, w_s only)"
        if reason is None and rank is None:
            reason = "no DCP rank operand"
        if reason is None and plan["multi_lane"] and lane is None:
            reason = f"lane axis {plan['lane_axis']} spans lanes but no lane operand"
        if reason is None:
            reason = qbovl_pairs_refusal(*ov_args, num_cores=plan["num_cores"])
        if reason is not None:
            _qbovl_pairs_log(f"QBOVL-PAIRS refused: {reason}")
            return ov_args, None
        extra = (rank,) if lane is None else (rank, lane)
        replicated = jax.sharding.PartitionSpec()
        specs = (replicated,) * len(ov_args) + (sharded,) * len(extra)
        rows = ov_args[0].shape[0]
        m = -(-rows // QBOVL_PAIRS_ROW_ALIGN) * QBOVL_PAIRS_ROW_ALIGN
        _qbovl_pairs_log(
            f"QBOVL-PAIRS engaged: indexer-overlap q_b rows {rows} (kernel rows {m}),"
            f" world {plan['num_cores']}, mode {plan['mode']}, lane operand"
            f" {lane is not None}, collective id {COLLECTIVE_ID_QBOVL_PAIRS}"
        )
        return (*ov_args, *extra), specs
    except Exception as e:
        _qbovl_pairs_log(
            f"QBOVL-PAIRS refused: operands raised {type(e).__name__}: {e}"
        )
        return ov_args, None

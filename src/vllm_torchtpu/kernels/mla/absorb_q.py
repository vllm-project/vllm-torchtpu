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
    r = (x * c).astype(a.dtype).astype(jnp.float32) + (rot * s).astype(
        a.dtype
    ).astype(jnp.float32)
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
    block_t: int,
    k_dim: int,
    head_dim: int,
    nope: int,
    rank: int,
    *,
    flat_out: bool = False,
    rope: bool = False,
    resident_tokens: int = 0,
) -> int:
    """Estimated double-buffered + live VMEM bytes for one `fused_qb_absorb` block
    (`rope`: with its f32 rope table rows; `resident_tokens`: the token operands
    held whole in VMEM, single-buffered, instead of double-buffered blocks)."""
    grp = _FUSED_QB_HEAD_GROUP
    grp_cols = grp * head_dim
    pe_lanes = HEAD_TAIL_LANES
    fixed = (
        2 * k_dim * grp_cols  # wqb_ref (fp8)
        + 2 * 8 * grp_cols * 4  # sqb_ref (f32, padded to 8 sublanes)
        + 2 * grp * nope * rank * 2  # wuk_ref (bf16)
    )
    token_row = (
        k_dim  # qq_ref (fp8)
        + _FUSED_QB_LANES * 4  # qs_ref (f32)
        + (2 * HEAD_TAIL_LANES * 4 if rope else 0)  # rope_ref (f32)
    )
    out_mult = 2 if flat_out else 3
    per_tok = (
        grp_cols * (4 + 2)  # q_f32 + q_g
        + out_mult * grp * rank * 2  # double-buffered o_ref (+ stacked out_g if 3D)
        + out_mult * grp * pe_lanes * 2  # double-buffered pe_ref (+ stacked pe_g if 3D)
        + (rank * 2 if flat_out else 0)  # single-head dot product temporary
    )
    if resident_tokens:
        fixed += resident_tokens * token_row
    else:
        per_tok += 2 * token_row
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
        and _fused_qb_vmem_bytes(256, k_dim, head_dim, nope, rank, flat_out=flat_out)
        <= vmem_limit
    ):
        return 256
    if tokens >= _FUSED_QB_LANES and tokens % _FUSED_QB_LANES == 0:
        return _FUSED_QB_LANES
    return tokens


def _fused_qb_rope_plan(
    tokens: int, k_dim: int, head_dim: int, nope: int, rank: int, vmem_limit: int
) -> tuple[int, bool]:
    """Token block of the rope path and whether its token operands stay
    resident in VMEM. Resident, the head-group grid reads q_q, its scales and
    the rope table from HBM once instead of once per head group; 512-token
    blocks halve the W_q_b / W_UK tile pushes per row against 256. Both were
    measured faster at T = 4096 beside a SparseCore HBM stream."""
    for resident in (True, False):
        for block_t in (512, 256, _FUSED_QB_LANES):
            if tokens % block_t:
                continue
            need = _fused_qb_vmem_bytes(
                block_t,
                k_dim,
                head_dim,
                nope,
                rank,
                rope=True,
                resident_tokens=tokens if resident else 0,
            )
            if need <= vmem_limit:
                return block_t, resident
    return (_FUSED_QB_LANES if tokens % _FUSED_QB_LANES == 0 else tokens), False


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
    vmem_capacity = None if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    resident = False
    if rope:
        vmem_limit = (
            64 * 1024 * 1024 if vmem_capacity is None else vmem_capacity * 7 // 8
        )
        block_t, resident = _fused_qb_rope_plan(
            tokens, k_dim, head_dim, nope, rank, vmem_limit
        )
    else:
        vmem_limit = (
            64 * 1024 * 1024 if vmem_capacity is None else vmem_capacity * 3 // 4
        )
        block_t = _fused_qb_block_t(
            tokens, k_dim, head_dim, nope, rank, vmem_limit, flat_out=flat_out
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

            def _kern_flat_v2(
                qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, o_ref, pe_ref
            ):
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
        if resident:
            rows = pl.ds(pl.multiple_of(pl.program_id(1) * block_t, block_t), block_t)
            qq_ref, qs_ref = qq_ref.at[rows], qs_ref.at[rows]
            tab_ref = [ref.at[rows] for ref in tab_ref]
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

    def token_spec(width: int) -> pl.BlockSpec:
        if resident:
            return pl.BlockSpec(
                (tokens, width), lambda g, t: (0, 0), pipeline_mode=pl.Buffered(1)
            )
        return pl.BlockSpec((block_t, width), lambda g, t: (t, 0))

    return pl.pallas_call(
        _kern_flat if flat_out else _kern_3d,
        grid=(heads // grp, tokens // block_t),
        in_specs=[
            token_spec(k_dim),
            token_spec(lanes),
            pl.BlockSpec((k_dim, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((1, grp_cols), lambda g, t: (0, g)),
            pl.BlockSpec((grp, nope, rank), lambda g, t: (g, 0, 0)),
            *([token_spec(2 * pe_lanes)] if rope else []),
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=None if interpret else vmem_limit,
        ),
        **(
            {"interpret": pltpu.InterpretParams(detect_races=True)}
            if interpret
            else {}
        ),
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
    if (
        q_in.ndim != 2
        or w_qb.ndim != 2
        or s_qb.ndim not in (1, 2)
        or w_uk_t.ndim != 3
    ):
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
            or q_scale.shape
            not in ((tokens,), (tokens, 1), (tokens, _FUSED_QB_LANES))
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
    has_lane: bool,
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

    if has_lane:
        lane_ref, *refs = all_refs
        my_lane = lane_ref[0]
    else:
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

    def peer_id(j):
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
        pltpu.make_async_copy(
            recv_buf.at[c], recv_buf.at[c], recv_sem.at[c]
        ).wait()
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
    has_lane: bool,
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
    est_vmem = w_bytes + wk_bytes + out_bytes + comm_bytes + misc_bytes + 6 * 1024 * 1024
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
        has_lane=has_lane,
        heads=heads,
        head_dim=head_dim,
        nope=nope,
        rank=rank,
        prequant=prequant,
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2 if has_lane else 1,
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
def _call_qb_pairs_pq_lane(call, rank, lane, q_q, q_s_b, w_qb, s_qb_2d, w_uk_t):
    return call(
        rank,
        lane,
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


@functools.partial(jax.jit, static_argnums=(0,))
def _call_qb_pairs_bf16_lane(call, rank, lane, q_c, w_qb, s_qb_2d, w_uk_t):
    return call(
        rank,
        lane,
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
    if lane is not None and lane_axis is None:
        raise ValueError("lane requires lane_axis")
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
    has_lane = lane_axis is not None and lane is not None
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
        has_lane,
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
        if has_lane:
            assert lane is not None
            return _call_qb_pairs_pq_lane(
                call, rank_i32, lane.reshape(1).astype(jnp.int32), q_in, q_s_b, w_qb, s_qb_2d, w_uk_t
            )
        return _call_qb_pairs_pq(call, rank_i32, q_in, q_s_b, w_qb, s_qb_2d, w_uk_t)
    if has_lane:
        assert lane is not None
        return _call_qb_pairs_bf16_lane(
            call, rank_i32, lane.reshape(1).astype(jnp.int32), q_in, w_qb, s_qb_2d, w_uk_t
        )
    return _call_qb_pairs_bf16(call, rank_i32, q_in, w_qb, s_qb_2d, w_uk_t)

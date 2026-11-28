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
"""Per-head Gemma RMSNorm + partial NeoX RoPE of MiniMax M3's fused qkv rows.

One Pallas pass over ``qkv [T, (nq + 3 * nkv + 1) * D]`` (heads ``[q | k | v
| index_q | index_k]``) writes the normed and rotated q, k, index_q and
index_k and passes v through, with the numerics of
`attention.norm_rope_heads` (the TPU ``rms_norm`` provider and the FP32
rotary embedding): RMSNorm in f32 rounded to the activation dtype, then the
rotation in f32 rounded once.

The kernel's outputs have fixed layouts, so XLA cannot re-lay out the norm
and rope for the consumers of q: as XLA fusions they emitted q tokens-minor
and every consumer paid a relayout copy (the DCP query all-gather, ~49 us
per layer at 8K tokens on the c4 twin, j-db4e365d). With ``q_head_major``
q comes out ``[nq, T, D]``, the layout the DCP attention reads. With
``rotate`` q and index_q come out rotated for a 4-bit cache
(`msa_fp4.rotate_queries`): as an XLA dot on the kernel's output the
rotation re-laid q out (c64 8K-token step: ~0.3 ms per layer of rotation
fusions and copies, twin j-6bf91132).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

DEFAULT_BLOCK_TOKENS = 1280
_MIN_STEP_TOKENS = 256
# Double-buffered qkv (each piece's), cos_sin and output blocks: half the
# default 32 MiB of scoped VMEM, the rest left to the f32 temporaries.
_BLOCK_BYTES = 16 << 20


def _rope_matrices(head_dim: int, rotary_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """0 / +-1 matrices applied on the MXU (exact: one nonzero term per
    output): ``[D, D]`` moves each rotated lane's NeoX partner (``x2`` for
    ``x1`` and back) into place; ``[2, rotary_dim, D]`` spread ``cos_sin``
    into the cos and signed-sin factors of each lane."""
    half = rotary_dim // 2
    partner = np.zeros((head_dim, head_dim), np.float32)
    factors = np.zeros((2, rotary_dim, head_dim), np.float32)
    for j in range(half):
        partner[j + half, j] = partner[j, j + half] = 1.0
        factors[0, j, j] = factors[0, j, j + half] = 1.0
        factors[1, half + j, j] = -1.0  # o1 = x1 cos - x2 sin
        factors[1, half + j, j + half] = 1.0  # o2 = x2 cos + x1 sin
    return partner, factors


def _kernel(
    qkv_ref,
    cos_sin_ref,
    weight_ref,
    partner_ref,
    factors_ref,
    q_ref,
    k_ref,
    v_ref,
    iq_ref,
    ik_ref,
    *,
    hadamard_ref=None,
    num_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    eps,
    q_head_major,
):
    dtype = qkv_ref.dtype
    dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
    cos_sin = cos_sin_ref[...].astype(jnp.bfloat16)
    cos = dot(cos_sin, factors_ref[0])
    sin = dot(cos_sin, factors_ref[1])
    lane = jax.lax.broadcasted_iota(jnp.int32, cos.shape, 1)

    def rotated(x):
        # msa_fp4.rotate_queries (q and index_q): one bf16 pass, f32
        # accumulation, then 1 / D.
        return (dot(x, hadamard_ref[...]) * (1.0 / head_dim)).astype(dtype)

    def norm_rope(out, col, w_row, query=False):
        x = qkv_ref[:, col * head_dim : (col + 1) * head_dim].astype(jnp.float32)
        variance = jnp.mean(x * x, axis=1, keepdims=True)
        x = x * jax.lax.rsqrt(variance + eps) * weight_ref[pl.ds(w_row, 1), :]
        n = x.astype(dtype)
        partner = dot(n.astype(jnp.bfloat16), partner_ref[...])
        rope = n.astype(jnp.float32) * cos + partner * sin
        if query and hadamard_ref is not None:
            rope = jnp.where(lane < rotary_dim, rope, n.astype(jnp.float32))
            out[...] = rotated(rope.astype(dtype))
        else:
            # The normed head, then its rotated lanes over it (a masked store
            # in place of a select per element).
            out[...] = n
            out[:, :rotary_dim] = rope[:, :rotary_dim].astype(dtype)

    nq, nkv, d = num_heads, num_kv_heads, head_dim
    for h in range(nq):
        q_out = q_ref.at[h] if q_head_major else q_ref.at[:, pl.ds(h * d, d)]
        norm_rope(q_out, h, h, query=True)
    for h in range(nkv):
        cols = pl.ds(h * d, d)
        norm_rope(k_ref.at[:, cols], nq + h, nq + h)
        v_ref[:, cols] = qkv_ref[:, (nq + nkv + h) * d : (nq + nkv + h + 1) * d]
        norm_rope(iq_ref.at[:, cols], nq + 2 * nkv + h, nq + nkv + h, query=True)
    norm_rope(ik_ref, nq + 3 * nkv, nq + 2 * nkv)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "eps",
        "q_head_major",
        "rotate",
        "block_tokens",
        "piece_ranks",
        "interpret",
    ),
)
def qk_norm_rope(
    qkv: jax.Array | tuple[jax.Array, ...],
    cos_sin: jax.Array,
    weight: jax.Array,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_head_major: bool = False,
    rotate: bool = False,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    piece_ranks: int = 0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(q, k, v, index_q, index_k)`` of ``qkv [T, (nq + 3 * nkv + 1) * D]``.

    ``qkv`` may come as a tuple of row pieces of a sequence-parallel step
    (`_piece_rows`): piece ``p`` holds row block ``p`` of each of the
    `piece_ranks` ranks' shards; the outputs are in step order.

    ``cos_sin [T, rotary_dim]`` holds each token's ``cos | sin`` (the rotary
    cache rows of its position, in the activation dtype); ``weight [nq + 2 *
    nkv + 1, D]`` f32 the ``1 + w`` rows of the q, k, index_q and index_k
    heads. q is ``[nq, T, D]`` with `q_head_major`, else ``[T, nq * D]``;
    k, v and index_q ``[T, nkv * D]``, index_k ``[T, D]``. `rotate`: q and
    index_q times ``H / D`` (`msa_fp4.rotate_queries`).
    """
    pieces = tuple(qkv) if isinstance(qkv, (tuple, list)) else (qkv,)
    qkv = pieces[0]
    num_tokens = sum(p.shape[0] for p in pieces)
    nq, nkv, d = num_heads, num_kv_heads, head_dim
    if qkv.shape[1] != (nq + 3 * nkv + 1) * d or weight.shape != (nq + 2 * nkv + 1, d):
        raise ValueError(
            f"qkv {qkv.shape} / weight {weight.shape} do not hold {nq} query and "
            f"{nkv} KV heads of {d}."
        )
    if qkv.dtype != jnp.bfloat16:
        # The rope's partner lanes move on the MXU, exact for bf16 values.
        raise NotImplementedError(f"qk_norm_rope takes bf16 qkv, got {qkv.dtype}.")
    rotary_dim = cos_sin.shape[1]
    rows = lambda i: (i, 0)  # noqa: E731
    width = (len(pieces) + 1) * qkv.shape[1] + rotary_dim  # inputs and outputs
    block_tokens = min(block_tokens, _BLOCK_BYTES // (2 * qkv.dtype.itemsize * width))
    if len(pieces) > 1:
        block_t = max(1, min(num_tokens, block_tokens))
        piece_specs, block_t = _piece_rows(pieces, piece_ranks, block_t)
    else:
        block_t = _step_tokens(num_tokens, block_tokens)
        piece_specs = [pl.BlockSpec((block_t, qkv.shape[1]), rows)]
    kv_shape = jax.ShapeDtypeStruct((num_tokens, nkv * d), qkv.dtype)
    if q_head_major:
        q_spec = pl.BlockSpec((nq, block_t, d), lambda i: (0, i, 0))
        q_shape = jax.ShapeDtypeStruct((nq, num_tokens, d), qkv.dtype)
    else:
        q_spec = pl.BlockSpec((block_t, nq * d), rows)
        q_shape = jax.ShapeDtypeStruct((num_tokens, nq * d), qkv.dtype)
    kv_spec = pl.BlockSpec((block_t, nkv * d), rows)
    mats = [jnp.asarray(m, jnp.bfloat16) for m in _rope_matrices(d, rotary_dim)]
    mat_specs = [
        pl.BlockSpec((d, d), lambda i: (0, 0)),
        pl.BlockSpec((2, rotary_dim, d), lambda i: (0, 0, 0)),
    ]
    kernel = _kernel
    if rotate:
        mats.append(jnp.asarray(msa_fp4.hadamard(d), jnp.bfloat16))
        mat_specs.append(pl.BlockSpec((d, d), lambda i: (0, 0)))

        def kernel(qkv, cs, w, partner, factors, hadamard, *outs, **kw):
            return _kernel(
                qkv, cs, w, partner, factors, *outs, hadamard_ref=hadamard, **kw
            )

    if len(pieces) > 1:
        kernel = functools.partial(
            _pieces_kernel,
            kernel,
            len(pieces),
            num_tokens // (len(pieces) * piece_ranks) // block_t,
        )

    return pl.pallas_call(
        functools.partial(
            kernel,
            num_heads=nq,
            num_kv_heads=nkv,
            head_dim=d,
            rotary_dim=rotary_dim,
            eps=eps,
            q_head_major=q_head_major,
        ),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            *piece_specs,
            pl.BlockSpec((block_t, rotary_dim), rows),
            pl.BlockSpec(weight.shape, lambda i: (0, 0)),
            *mat_specs,
        ],
        out_specs=[
            q_spec,
            kv_spec,
            kv_spec,
            kv_spec,
            pl.BlockSpec((block_t, d), rows),
        ],
        out_shape=[
            q_shape,
            kv_shape,
            kv_shape,
            kv_shape,
            jax.ShapeDtypeStruct((num_tokens, d), qkv.dtype),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_qk_norm_rope",
    )(*pieces, cos_sin, weight.astype(jnp.float32), *mats)


def _step_tokens(num_tokens: int, block_tokens: int) -> int:
    """Rows of one grid step over one qkv block: the largest multiple of 16
    (the bf16 row tile) from _MIN_STEP_TOKENS up to `block_tokens` dividing
    the rows into at least two steps; else one whole-array block up to
    `block_tokens` rows (any row count), or 16-row multiples up to it, the
    last block partial.

    Every grid step costs fixed DMA turnaround, and a partial block computes
    its padding: 8192 rows took 39.3 us in 256-row steps, 27.6 us in 1024-row
    and 29.1 us in 1280-row ones (a partial last step); 7680 rows 27.5 us in
    1024-row steps and 25.6 us in 1280-row ones (tpu7x, one TensorCore)."""
    top = min(block_tokens, num_tokens // 2) // 16 * 16
    for tokens in range(top, _MIN_STEP_TOKENS - 1, -16):
        if num_tokens % tokens == 0:
            return tokens
    if num_tokens <= block_tokens:
        return max(1, num_tokens)
    return max(16, block_tokens // 16 * 16)


def _piece_rows(
    pieces: tuple[jax.Array, ...], ranks: int, block_t: int
) -> tuple[list[pl.BlockSpec], int]:
    """Input specs reading step-order row blocks of ``block_t`` rows from
    the pieces in place (step row block i is in one piece), and the block
    size: a divisor of a rank's rows per piece. A piece's block index stays
    put while another piece is read, so no block is fetched twice."""
    n, rows, width = len(pieces), pieces[0].shape[0], pieces[0].shape[1]
    if ranks < 1 or any(p.shape != pieces[0].shape for p in pieces) or rows % ranks:
        raise ValueError(
            f"{n} pieces of {[p.shape for p in pieces]} over {ranks} ranks"
        )
    per = rows // ranks
    # The largest 16-row multiple up to block_t dividing a rank's rows: gcd
    # gave 480 rows (7680-token steps) 32-row blocks, 4x slower (130 vs 33 us,
    # twin j-6a828fc0).
    tiles = [b for b in range(min(per, block_t) // 16 * 16, 0, -16) if per % b == 0]
    if not tiles:
        raise ValueError(f"{per} rows per rank and piece do not tile 16-row blocks")
    block_t = tiles[0]
    bpp = per // block_t  # blocks per rank and piece

    def spec(k):
        def index(i):
            r, p, h = i // (n * bpp), i // bpp % n, i % bpp
            h = jnp.where(p == k, h, jnp.where(p > k, bpp - 1, 0))
            return r * bpp + h, 0

        return pl.BlockSpec((block_t, width), index)

    return [spec(k) for k in range(n)], block_t


def _pieces_kernel(kernel, n, bpp, *refs, **kw):
    """`kernel` on the piece the grid step's step-order rows are in."""
    piece = pl.program_id(0) // bpp % n
    for k in range(n):

        @pl.when(piece == k)
        def _(k=k):
            kernel(refs[k], *refs[n:], **kw)

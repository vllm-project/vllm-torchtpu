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
q comes out ``[nq, T, D]``, the layout the DCP attention reads.

With ``rotate``, q and index_q also come out rotated for a 4-bit cache
(`msa_fp4.rotate_queries`, ``x @ H / D``) by one more MXU pass per head,
the same bits as XLA's rotation of the kernel's output.

``q_dtype`` (``float8_e4m3fn``) writes q cast from the activation dtype, the
same bits as an XLA convert of the kernel's output, without its own pass.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.compilation import cost_hint
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

DEFAULT_BLOCK_TOKENS = 256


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


# Rows of one MXU pass over the partner / Hadamard matrix: heads are stacked
# up to this many rows so each matrix is pushed once per pass, not per head
# (all 17 heads of the TP8 group-KV qkv up to 64 tokens).
_STACK_ROWS = 1088
# Heads stack on the bf16 sublane tile.
_STACK_TILE = 16


def _norm_rope_head(x, cos, sin, weight, partner, rotary_dim, eps):
    """One head's rows ``x [rows, D]`` RMS-normed with its ``1 + w`` row
    ``weight [1, D]`` (f32, rounded to x's dtype), then NeoX-rotated on its
    first ``rotary_dim`` lanes by ``cos`` / ``sin [rows, D]`` (f32, from
    ``factors``) with the partner lanes ``partner [D, D]`` moved on the MXU;
    rounded once to x's dtype."""
    dtype = x.dtype
    x = x.astype(jnp.float32)
    variance = jnp.mean(x * x, axis=1, keepdims=True)
    x = x * jax.lax.rsqrt(variance + eps) * weight
    n = x.astype(dtype)
    swapped = jnp.dot(
        n.astype(jnp.bfloat16), partner, preferred_element_type=jnp.float32
    )
    n = n.astype(jnp.float32)
    lane = jax.lax.broadcasted_iota(jnp.int32, cos.shape, 1)
    return jnp.where(lane < rotary_dim, n * cos + swapped * sin, n).astype(dtype)


def _cos_sin(cos_sin, factors_ref):
    """``cos_sin [rows, rotary_dim]`` -> the cos and signed-sin factors
    ``[rows, D]`` f32 of every lane (exact 0 / +-1 MXU products)."""
    cos_sin = cos_sin.astype(jnp.bfloat16)
    dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
    return dot(cos_sin, factors_ref[0]), dot(cos_sin, factors_ref[1])


class RowNormRope(NamedTuple):
    """`ag_matmul_e4m3.ag_matmul` epilogue: the norm + rope of `_kernel`
    (the same code, so the same bits as this kernel on the matmul's bf16
    output) of the output heads at columns ``cols`` (``head_dim`` wide),
    head i normed with row ``rows[i]`` of the weight table; the other
    columns pass through. Its row operand is the rows' ``cos_sin [T,
    rotary_dim]``, its constants `epilogue_constants`."""

    cols: tuple[int, ...]
    rows: tuple[int, ...]
    head_dim: int
    eps: float

    def __call__(self, out_ref, row_refs, const_refs):
        (cs_ref,) = row_refs
        weight_ref, partner_ref, factors_ref = const_refs
        cos, sin = _cos_sin(cs_ref[...], factors_ref)
        rotary_dim = cs_ref.shape[1]
        d = self.head_dim
        for col, row in zip(self.cols, self.rows):
            out_ref[:, col : col + d] = _norm_rope_head(
                out_ref[:, col : col + d],
                cos,
                sin,
                weight_ref[pl.ds(row, 1), :],
                partner_ref[...],
                rotary_dim,
                self.eps,
            )


def epilogue_constants(weight: jax.Array, head_dim: int, rotary_dim: int):
    """`RowNormRope`'s constants: the f32 weight table, the partner and
    factor matrices."""
    partner, factors = _rope_matrices(head_dim, rotary_dim)
    return (
        weight.astype(jnp.float32),
        jnp.asarray(partner, jnp.bfloat16),
        jnp.asarray(factors, jnp.bfloat16),
    )


def _kernel(
    qkv_ref,
    cos_sin_ref,
    weight_ref,
    partner_ref,
    factors_ref,
    *refs,
    num_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    eps,
    q_head_major,
    rotate,
):
    """Norm + rope of the heads ``qkv_ref`` holds: ``num_heads`` query heads,
    then (``num_kv_heads`` > 0) k, v, index_q and index_k; outputs follow any
    optional ``hadamard_ref`` (when `rotate`), in that order. Each head's
    partner lanes and rotation are the same per-row products as one dot per
    head; the heads share each matrix push (`stacked_dot`)."""
    hadamard_ref, out_refs = (refs[0], refs[1:]) if rotate else (None, refs)
    dtype = qkv_ref.dtype
    rows = qkv_ref.shape[0]
    dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
    cos, sin = _cos_sin(cos_sin_ref[...], factors_ref)
    lane = jax.lax.broadcasted_iota(jnp.int32, cos.shape, 1)
    per_pass = max(1, _STACK_ROWS // rows) if rows % _STACK_TILE == 0 else 1

    def stacked_dot(blocks, m_ref):
        """``[dot(b, m) for b in blocks]`` as one dot over the stacked rows."""
        x = blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=0)
        y = dot(x, m_ref[...])
        return [y[j * rows : (j + 1) * rows] for j in range(len(blocks))]

    nq, nkv, d = num_heads, num_kv_heads, head_dim
    out_it = iter(out_refs)
    q_ref = next(out_it) if nq else None
    k_ref, v_ref, iq_ref, ik_ref = out_it if nkv else (None,) * 4

    def store(ref, slot, y):
        """Head ``slot`` of output ``ref`` (head-major q: its leading index)."""
        if ref is q_ref and q_head_major:
            ref[slot] = y.astype(ref.dtype)
        else:
            ref[:, slot * d : (slot + 1) * d] = y.astype(ref.dtype)

    # (qkv head column, weight row, rotated, output ref, its head slot) of
    # each normed head; the rotated heads first, so they share passes.
    heads = [(h, h, rotate, q_ref, h) for h in range(nq)]
    if nkv:
        heads += [
            (nq + 2 * nkv + h, nq + nkv + h, rotate, iq_ref, h) for h in range(nkv)
        ]
        heads += [(nq + h, nq + h, False, k_ref, h) for h in range(nkv)]
        heads += [(nq + 3 * nkv, nq + 2 * nkv, False, ik_ref, 0)]
    # One group of heads per MXU pass, finished before the next (bounds the
    # live values to one pass's rows).
    for g0 in range(0, len(heads), per_pass):
        group = list(range(g0, min(g0 + per_pass, len(heads))))
        normed = []
        for i in group:
            col, w_row = heads[i][:2]
            x = qkv_ref[:, col * d : (col + 1) * d].astype(jnp.float32)
            variance = jnp.mean(x * x, axis=1, keepdims=True)
            x = x * jax.lax.rsqrt(variance + eps) * weight_ref[pl.ds(w_row, 1), :]
            normed.append(x.astype(dtype))
        partners = stacked_dot([n.astype(jnp.bfloat16) for n in normed], partner_ref)
        out = {}
        for i, n, partner in zip(group, normed, partners):
            n = n.astype(jnp.float32)
            out[i] = jnp.where(lane < rotary_dim, n * cos + partner * sin, n).astype(
                dtype
            )
        rotated = [i for i in group if heads[i][2]]
        if rotated:
            # msa_fp4.rotate_queries: an exact bf16 x +-1 MXU pass, then 1 / D.
            ys = stacked_dot(
                [out[i].astype(jnp.bfloat16) for i in rotated], hadamard_ref
            )
            for i, y in zip(rotated, ys):
                out[i] = (y * (1.0 / d)).astype(dtype)
        for i in group:
            store(*heads[i][3:], out[i])
    for h in range(nkv):
        v_ref[:, h * d : (h + 1) * d] = qkv_ref[
            :, (nq + nkv + h) * d : (nq + nkv + h + 1) * d
        ]


_STATIC = (
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "eps",
    "q_head_major",
    "rotate",
    "block_tokens",
    "interpret",
)


def _norm_rope_call(
    qkv,
    cos_sin,
    weight,
    *,
    num_heads,
    num_kv_heads,
    head_dim,
    eps,
    q_head_major,
    rotate,
    block_tokens,
    interpret,
    q_dtype=None,
) -> list[jax.Array]:
    """The kernel over the heads ``qkv`` holds (`_kernel`), its outputs in
    head order: q if ``num_heads``, then k, v, index_q, index_k if
    ``num_kv_heads``."""
    num_tokens = qkv.shape[0]
    nq, nkv, d = num_heads, num_kv_heads, head_dim
    kv_cols, kv_rows = (3 * nkv + 1, 2 * nkv + 1) if nkv else (0, 0)
    if qkv.shape[1] != (nq + kv_cols) * d or weight.shape != (nq + kv_rows, d):
        raise ValueError(
            f"qkv {qkv.shape} / weight {weight.shape} do not hold {nq} query and "
            f"{nkv} KV heads of {d}."
        )
    if qkv.dtype != jnp.bfloat16:
        # The rope's partner lanes move on the MXU, exact for bf16 values.
        raise NotImplementedError(f"qk_norm_rope takes bf16 qkv, got {qkv.dtype}.")
    rotary_dim = cos_sin.shape[1]
    # Whole-array blocks for small batches (any row count); else multiples
    # of the 16-row bf16 tile, the last block partial.
    block_t = max(1, min(num_tokens, block_tokens))
    rows = lambda i: (i, 0)  # noqa: E731
    out_specs, out_shape = [], []
    if nq:
        q_dtype = qkv.dtype if q_dtype is None else q_dtype
        if q_head_major:
            out_specs.append(pl.BlockSpec((nq, block_t, d), lambda i: (0, i, 0)))
            out_shape.append(jax.ShapeDtypeStruct((nq, num_tokens, d), q_dtype))
        else:
            out_specs.append(pl.BlockSpec((block_t, nq * d), rows))
            out_shape.append(jax.ShapeDtypeStruct((num_tokens, nq * d), q_dtype))
    if nkv:
        kv_spec = pl.BlockSpec((block_t, nkv * d), rows)
        kv_shape = jax.ShapeDtypeStruct((num_tokens, nkv * d), qkv.dtype)
        out_specs += [kv_spec] * 3 + [pl.BlockSpec((block_t, d), rows)]
        out_shape += [kv_shape] * 3 + [jax.ShapeDtypeStruct((num_tokens, d), qkv.dtype)]
    return pl.pallas_call(
        functools.partial(
            _kernel,
            num_heads=nq,
            num_kv_heads=nkv,
            head_dim=d,
            rotary_dim=rotary_dim,
            eps=eps,
            q_head_major=q_head_major,
            rotate=rotate,
        ),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((block_t, qkv.shape[1]), rows),
            pl.BlockSpec((block_t, rotary_dim), rows),
            pl.BlockSpec(weight.shape, lambda i: (0, 0)),
            pl.BlockSpec((d, d), lambda i: (0, 0)),
            pl.BlockSpec((2, rotary_dim, d), lambda i: (0, 0, 0)),
        ]
        + ([pl.BlockSpec((d, d), lambda i: (0, 0))] if rotate else []),
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        cost_estimate=cost_hint.estimate("qk_rope", num_tokens),
        name="minimax_m3_qk_norm_rope",
    )(
        qkv,
        cos_sin,
        weight.astype(jnp.float32),
        *(jnp.asarray(m, jnp.bfloat16) for m in _rope_matrices(d, rotary_dim)),
        *([jnp.asarray(msa_fp4.hadamard(d), jnp.bfloat16)] if rotate else []),
    )


@functools.partial(jax.jit, static_argnames=(*_STATIC, "q_dtype"))
def qk_norm_rope(
    qkv: jax.Array,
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
    interpret: bool = False,
    q_dtype=None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(q, k, v, index_q, index_k)`` of ``qkv [T, (nq + 3 * nkv + 1) * D]``.

    ``cos_sin [T, rotary_dim]`` holds each token's ``cos | sin`` (the rotary
    cache rows of its position, in the activation dtype); ``weight [nq + 2 *
    nkv + 1, D]`` f32 the ``1 + w`` rows of the q, k, index_q and index_k
    heads. q is ``[nq, T, D]`` with `q_head_major`, else ``[T, nq * D]``;
    k, v and index_q ``[T, nkv * D]``, index_k ``[T, D]``. `rotate`: q and
    index_q rotated as `msa_fp4.rotate_queries` would. `q_dtype`: q's dtype
    (default qkv's).
    """
    if not num_heads or not num_kv_heads:
        raise ValueError(
            "qk_norm_rope norms query and KV heads; see qk_norm_rope_q / _kv."
        )
    return tuple(
        _norm_rope_call(
            qkv,
            cos_sin,
            weight,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=eps,
            q_head_major=q_head_major,
            rotate=rotate,
            block_tokens=block_tokens,
            interpret=interpret,
            q_dtype=q_dtype,
        )
    )


@functools.partial(jax.jit, static_argnames=_STATIC)
def qk_norm_rope_kv(
    kv: jax.Array,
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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`qk_norm_rope`'s ``(k, v, index_q, index_k)`` alone, of the KV columns
    ``kv [T, (3 * nkv + 1) * D]`` of qkv; ``weight`` is `qk_norm_rope`'s
    full table (its query rows are skipped)."""
    return tuple(
        _norm_rope_call(
            kv,
            cos_sin,
            weight[num_heads:],
            num_heads=0,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=eps,
            q_head_major=q_head_major,
            rotate=rotate,
            block_tokens=block_tokens,
            interpret=interpret,
        )
    )


@functools.partial(jax.jit, static_argnames=(*_STATIC, "q_dtype"))
def qk_norm_rope_q(
    q: jax.Array,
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
    interpret: bool = False,
    q_dtype=None,
) -> jax.Array:
    """`qk_norm_rope`'s q alone, of the query columns ``q [T, nq * D]`` of
    qkv, in `q_dtype`; ``weight`` is `qk_norm_rope`'s full table."""
    (out,) = _norm_rope_call(
        q,
        cos_sin,
        weight[:num_heads],
        num_heads=num_heads,
        num_kv_heads=0,
        head_dim=head_dim,
        eps=eps,
        q_head_major=q_head_major,
        rotate=rotate,
        block_tokens=block_tokens,
        interpret=interpret,
        q_dtype=q_dtype,
    )
    return out

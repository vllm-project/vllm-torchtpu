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

With ``extra_index_heads`` (TPU_MINIMAX_M3_MSA_INDEX_Q_LOCAL) qkv carries
that many more index_q heads after index_k (the other TP ranks' index heads,
`attention.extend_index_q_columns`); ``emit_extra`` norms and rotates them
like index_q (same weight row, same code, so the same bits as their owner
rank's index_q) into a sixth output ``[T, extra * D]``.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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
    *extra_refs,
    num_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    eps,
    q_head_major,
    extra_index_heads=0,
):
    dtype = qkv_ref.dtype
    dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
    cos_sin = cos_sin_ref[...].astype(jnp.bfloat16)
    cos = dot(cos_sin, factors_ref[0])
    sin = dot(cos_sin, factors_ref[1])
    lane = jax.lax.broadcasted_iota(jnp.int32, cos.shape, 1)

    def norm_rope(col, w_row):
        x = qkv_ref[:, col * head_dim : (col + 1) * head_dim].astype(jnp.float32)
        variance = jnp.mean(x * x, axis=1, keepdims=True)
        x = x * jax.lax.rsqrt(variance + eps) * weight_ref[pl.ds(w_row, 1), :]
        n = x.astype(dtype)
        partner = dot(n.astype(jnp.bfloat16), partner_ref[...])
        n = n.astype(jnp.float32)
        return jnp.where(lane < rotary_dim, n * cos + partner * sin, n).astype(dtype)

    nq, nkv, d = num_heads, num_kv_heads, head_dim
    for h in range(nq):
        if q_head_major:
            q_ref[h] = norm_rope(h, h)
        else:
            q_ref[:, h * d : (h + 1) * d] = norm_rope(h, h)
    for h in range(nkv):
        k_ref[:, h * d : (h + 1) * d] = norm_rope(nq + h, nq + h)
        v_ref[:, h * d : (h + 1) * d] = qkv_ref[
            :, (nq + nkv + h) * d : (nq + nkv + h + 1) * d
        ]
        iq_ref[:, h * d : (h + 1) * d] = norm_rope(nq + 2 * nkv + h, nq + nkv + h)
    ik_ref[...] = norm_rope(nq + 3 * nkv, nq + 2 * nkv)
    if extra_refs:
        (xq_ref,) = extra_refs
        for h in range(extra_index_heads):
            xq_ref[:, h * d : (h + 1) * d] = norm_rope(nq + 3 * nkv + 1 + h, nq + nkv)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "eps",
        "q_head_major",
        "block_tokens",
        "interpret",
        "extra_index_heads",
        "emit_extra",
    ),
)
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
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    interpret: bool = False,
    extra_index_heads: int = 0,
    emit_extra: bool = False,
) -> tuple[jax.Array, ...]:
    """``(q, k, v, index_q, index_k)`` of ``qkv [T, (nq + 3 * nkv + 1) * D]``.

    ``cos_sin [T, rotary_dim]`` holds each token's ``cos | sin`` (the rotary
    cache rows of its position, in the activation dtype); ``weight [nq + 2 *
    nkv + 1, D]`` f32 the ``1 + w`` rows of the q, k, index_q and index_k
    heads. q is ``[nq, T, D]`` with `q_head_major`, else ``[T, nq * D]``;
    k, v and index_q ``[T, nkv * D]``, index_k ``[T, D]``. With
    `extra_index_heads` E qkv is ``[T, (nq + 3 * nkv + 1 + E) * D]``; with
    `emit_extra` a sixth output holds those E heads normed and rotated like
    index_q, ``[T, E * D]``.
    """
    num_tokens = qkv.shape[0]
    nq, nkv, d = num_heads, num_kv_heads, head_dim
    ne = extra_index_heads
    if emit_extra and not ne:
        raise ValueError("emit_extra needs extra_index_heads > 0.")
    if qkv.shape[1] != (nq + 3 * nkv + 1 + ne) * d or weight.shape != (
        nq + 2 * nkv + 1,
        d,
    ):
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
    kv_shape = jax.ShapeDtypeStruct((num_tokens, nkv * d), qkv.dtype)
    if q_head_major:
        q_spec = pl.BlockSpec((nq, block_t, d), lambda i: (0, i, 0))
        q_shape = jax.ShapeDtypeStruct((nq, num_tokens, d), qkv.dtype)
    else:
        q_spec = pl.BlockSpec((block_t, nq * d), rows)
        q_shape = jax.ShapeDtypeStruct((num_tokens, nq * d), qkv.dtype)
    kv_spec = pl.BlockSpec((block_t, nkv * d), rows)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            num_heads=nq,
            num_kv_heads=nkv,
            head_dim=d,
            rotary_dim=rotary_dim,
            eps=eps,
            q_head_major=q_head_major,
            extra_index_heads=ne,
        ),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=[
            pl.BlockSpec((block_t, qkv.shape[1]), rows),
            pl.BlockSpec((block_t, rotary_dim), rows),
            pl.BlockSpec(weight.shape, lambda i: (0, 0)),
            pl.BlockSpec((d, d), lambda i: (0, 0)),
            pl.BlockSpec((2, rotary_dim, d), lambda i: (0, 0, 0)),
        ],
        out_specs=[
            q_spec,
            kv_spec,
            kv_spec,
            kv_spec,
            pl.BlockSpec((block_t, d), rows),
        ]
        + ([pl.BlockSpec((block_t, ne * d), rows)] if emit_extra else []),
        out_shape=[
            q_shape,
            kv_shape,
            kv_shape,
            kv_shape,
            jax.ShapeDtypeStruct((num_tokens, d), qkv.dtype),
        ]
        + (
            [jax.ShapeDtypeStruct((num_tokens, ne * d), qkv.dtype)]
            if emit_extra
            else []
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_qk_norm_rope",
    )(
        qkv,
        cos_sin,
        weight.astype(jnp.float32),
        *(jnp.asarray(m, jnp.bfloat16) for m in _rope_matrices(d, rotary_dim)),
    )

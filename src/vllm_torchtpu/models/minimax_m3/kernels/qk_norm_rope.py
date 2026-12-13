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

With ``rotate_q`` q comes out rotated, ``(q @ H) / D`` for the Sylvester
Hadamard matrix ``H`` (`msa_fp4.rotate_queries` of the unrotated q, bit for
bit: the same bf16 operands and one bf16 MXU pass accumulated in f32, the
same exact power-of-two scale and one rounding to bf16), so a 4-bit cache's
attention skips its separate rotation pass over q.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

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
    rotate_q,
    extra_index_heads=0,
):
    if rotate_q:
        hadamard_ref, *refs = refs
    if extra_index_heads:
        xin_ref, *refs = refs
    q_ref, k_ref, v_ref, iq_ref, ik_ref, *xq_refs = refs
    dtype = qkv_ref.dtype
    dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
    cos_sin = cos_sin_ref[...].astype(jnp.bfloat16)
    cos = dot(cos_sin, factors_ref[0])
    sin = dot(cos_sin, factors_ref[1])
    lane = jax.lax.broadcasted_iota(jnp.int32, cos.shape, 1)

    def norm_rope(col, w_row, src_ref=qkv_ref):
        x = src_ref[:, col * head_dim : (col + 1) * head_dim].astype(jnp.float32)
        variance = jnp.mean(x * x, axis=1, keepdims=True)
        x = x * jax.lax.rsqrt(variance + eps) * weight_ref[pl.ds(w_row, 1), :]
        n = x.astype(dtype)
        partner = dot(n.astype(jnp.bfloat16), partner_ref[...])
        n = n.astype(jnp.float32)
        return jnp.where(lane < rotary_dim, n * cos + partner * sin, n).astype(dtype)

    def query(h):
        q = norm_rope(h, h)
        if rotate_q:
            # `msa_fp4.rotate_queries`: `_hadamard_dot` (bf16 x +-1 bf16, f32
            # accumulation), times the power-of-two 1 / D, one cast.
            y = dot(q, hadamard_ref[...])
            q = (y * (1.0 / head_dim)).astype(dtype)
        return q

    nq, nkv, d = num_heads, num_kv_heads, head_dim
    for h in range(nq):
        if q_head_major:
            q_ref[h] = query(h)
        else:
            q_ref[:, h * d : (h + 1) * d] = query(h)
    for h in range(nkv):
        k_ref[:, h * d : (h + 1) * d] = norm_rope(nq + h, nq + h)
        v_ref[:, h * d : (h + 1) * d] = qkv_ref[
            :, (nq + nkv + h) * d : (nq + nkv + h + 1) * d
        ]
        iq_ref[:, h * d : (h + 1) * d] = norm_rope(nq + 2 * nkv + h, nq + nkv + h)
    ik_ref[...] = norm_rope(nq + 3 * nkv, nq + 2 * nkv)
    # The other lanes' index heads (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q):
    # the index_q norm row, the same per-head steps as iq_ref's.
    for e in range(extra_index_heads):
        xq_refs[0][:, e * d : (e + 1) * d] = norm_rope(e, nq + nkv, xin_ref)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "eps",
        "q_head_major",
        "rotate_q",
        "block_tokens",
        "interpret",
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
    rotate_q: bool = False,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    interpret: bool = False,
    extra: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """``(q, k, v, index_q, index_k)`` of ``qkv [T, (nq + 3 * nkv + 1) * D]``.

    ``cos_sin [T, rotary_dim]`` holds each token's ``cos | sin`` (the rotary
    cache rows of its position, in the activation dtype); ``weight [nq + 2 *
    nkv + 1, D]`` f32 the ``1 + w`` rows of the q, k, index_q and index_k
    heads. q is ``[nq, T, D]`` with `q_head_major`, else ``[T, nq * D]``;
    k, v and index_q ``[T, nkv * D]``, index_k ``[T, D]``. With `rotate_q`
    q holds `msa_fp4.rotate_queries` of those values (same layout).

    `extra` ``[T, E * D]``: E more index_q heads (the other lanes',
    TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q), normed with the index_q row (one
    KV head) and rotated like index_q; a sixth output ``[T, E * D]`` holds
    them. The first five outputs are unchanged.
    """
    num_tokens = qkv.shape[0]
    nq, nkv, d = num_heads, num_kv_heads, head_dim
    ne = 0 if extra is None else extra.shape[1] // d
    if extra is not None and (
        nkv != 1 or extra.shape != (num_tokens, ne * d) or extra.dtype != qkv.dtype
    ):
        raise ValueError(f"extra index heads {extra.shape} {extra.dtype}")
    if qkv.shape[1] != (nq + 3 * nkv + 1) * d or weight.shape != (nq + 2 * nkv + 1, d):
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
    in_specs = [
        pl.BlockSpec((block_t, qkv.shape[1]), rows),
        pl.BlockSpec((block_t, rotary_dim), rows),
        pl.BlockSpec(weight.shape, lambda i: (0, 0)),
        pl.BlockSpec((d, d), lambda i: (0, 0)),
        pl.BlockSpec((2, rotary_dim, d), lambda i: (0, 0, 0)),
    ]
    operands = [
        qkv,
        cos_sin,
        weight.astype(jnp.float32),
        *(jnp.asarray(m, jnp.bfloat16) for m in _rope_matrices(d, rotary_dim)),
    ]
    if rotate_q:
        in_specs.append(pl.BlockSpec((d, d), lambda i: (0, 0)))
        operands.append(jnp.asarray(msa_fp4.hadamard(d), jnp.bfloat16))
    if ne:
        in_specs.append(pl.BlockSpec((block_t, ne * d), rows))
        operands.append(extra)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            num_heads=nq,
            num_kv_heads=nkv,
            head_dim=d,
            rotary_dim=rotary_dim,
            eps=eps,
            q_head_major=q_head_major,
            rotate_q=rotate_q,
            extra_index_heads=ne,
        ),
        grid=(pl.cdiv(num_tokens, block_t),),
        in_specs=in_specs,
        out_specs=[
            q_spec,
            kv_spec,
            kv_spec,
            kv_spec,
            pl.BlockSpec((block_t, d), rows),
        ]
        + ([pl.BlockSpec((block_t, ne * d), rows)] if ne else []),
        out_shape=[
            q_shape,
            kv_shape,
            kv_shape,
            kv_shape,
            jax.ShapeDtypeStruct((num_tokens, d), qkv.dtype),
        ]
        + ([jax.ShapeDtypeStruct((num_tokens, ne * d), qkv.dtype)] if ne else []),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_qk_norm_rope",
    )(*operands)

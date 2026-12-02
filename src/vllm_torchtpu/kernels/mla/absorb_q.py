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
"""

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Tokens per grid step, measured fastest at 64 heads x 512; 256 does not fit
# VMEM beside W_UK.
MAX_BLOCK_TOKENS = 128
# Below this, XLA's matmul is as fast: it prefetches W_UK into VMEM under the
# previous op, while the kernel has to read it itself (measured at decode).
MIN_TOKENS = 256
# The 2-D input leaves VMEM for 256 tokens per grid step beside W_UK.
MAX_HEAD_BLOCK_TOKENS = 256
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
    heads, _, rank = w_uk_t.shape
    pe_lanes = HEAD_TAIL_LANES
    assert tokens >= MIN_TOKENS, tokens
    block = min(tokens, MAX_HEAD_BLOCK_TOKENS)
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
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8,
        ),
    )(q2d, w_uk_t)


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


def absorb_q_head_or_einsum(q2d: Array, w_uk_t: Array) -> tuple[Array, Array]:
    """`absorb_q_head` for `T >= MIN_TOKENS`, or equivalent einsum + tail slice."""
    tokens = q2d.shape[0]
    if tokens >= MIN_TOKENS:
        return absorb_q_head(q2d, w_uk_t)
    heads, nope, _ = w_uk_t.shape
    head_dim = q2d.shape[1] // heads
    q3d = q2d.reshape(tokens, heads, head_dim)
    out = jnp.einsum(
        "thd,hdr->thr", q3d[:, :, :nope], w_uk_t, preferred_element_type=jnp.float32
    ).astype(q2d.dtype)
    return out, q3d[:, :, head_dim - HEAD_TAIL_LANES :]


_FUSED_QB_HEAD_GROUP, _FUSED_QB_LANES = 8, 128


def _fused_qb_vmem_bytes(
    block_t: int, k_dim: int, head_dim: int, nope: int, rank: int
) -> int:
    """Estimated double-buffered + live VMEM bytes for one `fused_qb_absorb` block."""
    grp, grp_cols = _FUSED_QB_HEAD_GROUP, _FUSED_QB_HEAD_GROUP * head_dim
    fixed = 2 * k_dim * grp_cols + 64 * grp_cols + 4 * grp * nope * rank
    tok = (
        2 * k_dim
        + 8 * _FUSED_QB_LANES
        + 6 * (grp_cols + grp * (rank + HEAD_TAIL_LANES))
    )
    return fixed + block_t * tok


def _fused_qb_block_t(
    tokens: int, k_dim: int, head_dim: int, nope: int, rank: int, vmem_limit: int
) -> int:
    """Token block height: 256 or 128 when divisible and VMEM fits, else `tokens`."""
    if (
        tokens >= 256
        and not tokens % 256
        and _fused_qb_vmem_bytes(256, k_dim, head_dim, nope, rank) <= vmem_limit
    ):
        return 256
    if tokens >= _FUSED_QB_LANES and not tokens % _FUSED_QB_LANES:
        return _FUSED_QB_LANES
    return tokens


def _fused_qb_rejection(
    q_q: Array, q_scale: Array, w_qb: Array, s_qb: Array, w_uk_t: Array, min_tokens: int
) -> tuple[bool, str | None]:
    """Return `(below_cutoff, reason)`; `(False, None)` when eligible."""
    if (q_q.ndim, w_qb.ndim, s_qb.ndim, w_uk_t.ndim) != (2, 2, 1, 3):
        return False, "unexpected operand rank"
    tokens, k_dim = q_q.shape
    heads, nope, rank = w_uk_t.shape
    if tokens < min_tokens:
        return True, f"tokens={tokens} < min_tokens={min_tokens}"
    align = _FUSED_QB_LANES if min_tokens >= MIN_TOKENS else 16
    lanes, grp, f8 = _FUSED_QB_LANES, _FUSED_QB_HEAD_GROUP, jnp.float8_e4m3fn
    if tokens % align or k_dim <= 0 or k_dim % lanes or heads < grp or heads % grp:
        return False, f"unaligned/mismatched shapes (align={align}, rank={rank})"
    if w_qb.shape[0] != k_dim or w_qb.shape[1] % heads or rank <= 0 or rank % lanes:
        return False, f"unaligned/mismatched shapes (align={align}, rank={rank})"
    head_dim = w_qb.shape[1] // heads
    dtypes = (q_q.dtype, w_qb.dtype, s_qb.dtype, q_scale.dtype, w_uk_t.dtype)
    if (
        head_dim < max(nope, HEAD_TAIL_LANES)
        or head_dim % lanes
        or dtypes != (f8, f8, jnp.float32, jnp.float32, jnp.bfloat16)
        or s_qb.shape != (heads * head_dim,)
        or q_scale.size != tokens
    ):
        return False, f"unsupported dtypes/head_dim (head_dim={head_dim})"
    try:
        info = pltpu.get_tpu_info()
    except ValueError:
        return False, "TPU target info unavailable (ValueError)"
    if info.num_cores != 1:
        return False, f"requires single-core TPU, got num_cores={info.num_cores}"
    if not info.is_matmul_supported(f8, f8):
        return False, "fp8_e4m3fn matmul not supported on target TPU"
    vmem_limit = info.vmem_capacity_bytes * 3 // 4
    block_t = _fused_qb_block_t(tokens, k_dim, head_dim, nope, rank, vmem_limit)
    need = _fused_qb_vmem_bytes(block_t, k_dim, head_dim, nope, rank)
    if need > vmem_limit:
        return False, f"VMEM {need} B > limit {vmem_limit} B (block_t={block_t})"
    return False, None


def can_use_fused_qb_absorb(
    q_q: Array,
    q_scale: Array,
    w_qb: Array,
    s_qb: Array,
    w_uk_t: Array,
    *,
    min_tokens: int = MIN_TOKENS,
) -> bool:
    """Whether `fused_qb_absorb` serves these shapes, dtypes, and TPU target."""
    return _fused_qb_rejection(q_q, q_scale, w_qb, s_qb, w_uk_t, min_tokens)[1] is None


def fused_qb_absorb(
    q_q: Array, q_scale: Array, w_qb: Array, s_qb: Array, w_uk_t: Array
) -> tuple[Array, Array]:
    """Fused `q_b_proj` + `absorb_q_head` keeping `[T, H * head_dim]` bf16 q in VMEM."""
    tokens, k_dim = q_q.shape
    heads, nope, rank = w_uk_t.shape
    hd = w_qb.shape[1] // heads
    grp, pe, bf16, f32 = (
        _FUSED_QB_HEAD_GROUP,
        HEAD_TAIL_LANES,
        jnp.bfloat16,
        jnp.float32,
    )
    vmem_limit = pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    bt = _fused_qb_block_t(tokens, k_dim, hd, nope, rank, vmem_limit)

    def _kern(qq_ref, qs_ref, wqb_ref, sqb_ref, wuk_ref, o_ref, pe_ref):
        q_f32 = jnp.dot(qq_ref[...], wqb_ref[...], preferred_element_type=f32)
        q_g = (q_f32 * qs_ref[...] * sqb_ref[...]).astype(bf16)
        out_g = [
            jnp.dot(
                q_g[:, h * hd : h * hd + nope], wuk_ref[h], preferred_element_type=f32
            ).astype(bf16)
            for h in range(grp)
        ]
        o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out_g))
        pe_ref[...] = pltpu.einshape(
            "htd->thd",
            jnp.stack([q_g[:, (h + 1) * hd - pe : (h + 1) * hd] for h in range(grp)]),
        )

    gc = grp * hd
    return pl.pallas_call(
        _kern,
        grid=(heads // grp, tokens // bt),
        in_specs=[
            pl.BlockSpec((bt, k_dim), lambda g, t: (t, 0)),
            pl.BlockSpec((bt, 1), lambda g, t: (t, 0)),
            pl.BlockSpec((k_dim, gc), lambda g, t: (0, g)),
            pl.BlockSpec((1, gc), lambda g, t: (0, g)),
            pl.BlockSpec((grp, nope, rank), lambda g, t: (g, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bt, grp, rank), lambda g, t: (t, g, 0)),
            pl.BlockSpec((bt, grp, pe), lambda g, t: (t, g, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), bf16),
            jax.ShapeDtypeStruct((tokens, heads, pe), bf16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"), vmem_limit_bytes=vmem_limit
        ),
        name=f"fused_qb_absorb_t{tokens}_h{heads}",
    )(q_q, q_scale.reshape(tokens, 1), w_qb, s_qb.reshape(1, heads * hd), w_uk_t)


def run_fused_qb_or_fallback(
    q_q: Array,
    q_scale: Array,
    w_qb: Array,
    s_qb: Array,
    w_uk_t: Array,
    *,
    min_tokens: int = MIN_TOKENS,
) -> tuple[Array, Array]:
    """Run `fused_qb_absorb` if supported, else `xla_prequantized_matmul` + absorb."""
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

    q_s = q_scale.astype(jnp.float32).reshape(-1)
    s_qb_f = s_qb.astype(jnp.float32).reshape(-1)
    w_uk = w_uk_t.astype(jnp.bfloat16)
    below_cutoff, reason = _fused_qb_rejection(q_q, q_s, w_qb, s_qb_f, w_uk, min_tokens)
    if reason is None:
        return fused_qb_absorb(q_q, q_s, w_qb, s_qb_f, w_uk)
    if not below_cutoff:
        t, k = q_q.shape[:2] if q_q.ndim >= 2 else (0, 0)
        h = w_uk.shape[0] if w_uk.ndim >= 1 else 0
        hd = w_qb.shape[1] // h if (w_qb.ndim == 2 and h > 0) else 0
        msg = "fused_qb_absorb: unfused fallback (t=%d, k=%d, h=%d, hd=%d): %s"
        logger.warning_once(msg, t, k, h, hd, reason)
    q_proj = xla_prequantized_matmul(
        q_q, q_s.reshape(q_q.shape[0], 1), w_qb, s_qb_f, jnp.bfloat16
    )
    return absorb_q_head_or_einsum(q_proj, w_uk)

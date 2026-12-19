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
"""Fused QKV-split + per-head QK-RMSNorm + MXU NeoX M-RoPE for Qwen3-VL on TPU v6e."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas as torch_pallas

_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _neox_swap_matrix(head_dim: int) -> np.ndarray:
    """Exact signed half-swap matrix P such that:
    (y @ P)[..., :half] = -y[..., half:]
    (y @ P)[..., half:] = +y[..., :half]
    """
    half = head_dim // 2
    p = np.zeros((head_dim, head_dim), dtype=np.float32)
    idx = np.arange(half)
    p[idx + half, idx] = -1.0
    p[idx, idx + half] = 1.0
    return p


def _neox_swap_matrix_256(head_dim: int = 128) -> np.ndarray:
    """Block-diagonal 2-head NeoX swap matrix (256x256); fills the v6e 256-wide MXU."""
    half = head_dim // 2
    p = np.zeros((2 * head_dim, 2 * head_dim), dtype=np.float32)
    idx = np.arange(half)
    for base in (0, head_dim):
        p[base + idx + half, base + idx] = -1.0
        p[base + idx, base + idx + half] = 1.0
    return p


def _qk_norm_neox_rope_kernel(
    qkv_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p_ref,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> None:
    cos_f32 = cos_ref[...].astype(jnp.float32)  # [bm, head_dim]
    sin_f32 = sin_ref[...].astype(jnp.float32)  # [bm, head_dim]
    wq_f32 = wq_ref[...].astype(jnp.float32)  # [1, head_dim]
    wk_f32 = wk_ref[...].astype(jnp.float32)  # [1, head_dim]
    p_mat = p_ref[...]  # [head_dim, head_dim] bf16
    inv_d = 1.0 / float(head_dim)

    # 1. Q heads: columns [0 : num_q_heads * head_dim]
    for h in range(num_q_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        x = qkv_ref[:, sl].astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(
            jnp.sum(jnp.square(x), axis=-1, keepdims=True) * inv_d + eps
        )
        y = (x * inv_rms * wq_f32).astype(jnp.bfloat16)
        swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
        q_out_ref[:, sl] = (y.astype(jnp.float32) * cos_f32 + swapped * sin_f32).astype(
            q_out_ref.dtype
        )

    # 2. K heads: columns [q_dim : q_dim + kv_dim]
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    for h in range(num_kv_heads):
        src_sl = slice(q_dim + h * head_dim, q_dim + (h + 1) * head_dim)
        dst_sl = slice(h * head_dim, (h + 1) * head_dim)
        x = qkv_ref[:, src_sl].astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(
            jnp.sum(jnp.square(x), axis=-1, keepdims=True) * inv_d + eps
        )
        y = (x * inv_rms * wk_f32).astype(jnp.bfloat16)
        swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
        k_out_ref[:, dst_sl] = (
            y.astype(jnp.float32) * cos_f32 + swapped * sin_f32
        ).astype(k_out_ref.dtype)

    # 3. V heads: direct VMEM copy out (avoids separate qkv.split HBM pass)
    v_out_ref[...] = qkv_ref[:, q_dim + kv_dim : q_dim + 2 * kv_dim]


def _pick_bm(rows: int) -> int:
    for cand in (640, 512, 384, 256, 128):
        if rows >= cand and rows % cand == 0:
            return cand
    raise ValueError(f"v6e_qk_norm_neox_rope requires rows % 128 == 0, got {rows}")


def _fused_qkv_qk_norm_neox_rope_jax(
    qkv: jax.Array,  # [M, q_dim + 2*kv_dim] bf16
    wq: jax.Array,  # [head_dim] bf16
    wk: jax.Array,  # [head_dim] bf16
    cos_full: jax.Array,  # [M, head_dim] bf16/f32 = cat(cos_half, cos_half)
    sin_full: jax.Array,  # [M, head_dim] bf16/f32 = cat(sin_half, sin_half)
    *,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rows, total_dim = qkv.shape
    assert total_dim == q_dim + 2 * kv_dim
    bm = _pick_bm(rows)
    p_bf16 = jnp.asarray(_neox_swap_matrix(head_dim), dtype=jnp.bfloat16)
    return pl.pallas_call(
        functools.partial(
            _qk_norm_neox_rope_kernel,
            eps=eps,
            head_dim=head_dim,
            num_q_heads=q_dim // head_dim,
            num_kv_heads=kv_dim // head_dim,
        ),
        grid=(rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, total_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, head_dim), lambda i: (0, 0)),
            pl.BlockSpec((1, head_dim), lambda i: (0, 0)),
            pl.BlockSpec((bm, head_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, head_dim), lambda i: (i, 0)),
            pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((bm, q_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, kv_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, kv_dim), lambda i: (i, 0)),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((rows, q_dim), qkv.dtype),
            jax.ShapeDtypeStruct((rows, kv_dim), qkv.dtype),
            jax.ShapeDtypeStruct((rows, kv_dim), qkv.dtype),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qk_norm_neox_rope_m{rows}_q{q_dim}_kv{kv_dim}_b{bm}",
    )(qkv, wq.reshape(1, head_dim), wk.reshape(1, head_dim), cos_full, sin_full, p_bf16)


@functools.cache
def get_v6e_qk_norm_neox_rope_op(q_dim: int, kv_dim: int, head_dim: int, eps: float):
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    op_name = (
        f"pallas::v6e_qk_norm_neox_rope_q{q_dim}_kv{kv_dim}_d{head_dim}_e{eps_tag}"
    )
    op = torch_pallas.jax_op(
        op_name,
        functools.partial(
            _fused_qkv_qk_norm_neox_rope_jax,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
    )
    op.register_fake(
        lambda qkv, wq, wk, cos_full, sin_full: (
            torch.empty((qkv.shape[0], q_dim), dtype=qkv.dtype, device=qkv.device),
            torch.empty((qkv.shape[0], kv_dim), dtype=qkv.dtype, device=qkv.device),
            torch.empty((qkv.shape[0], kv_dim), dtype=qkv.dtype, device=qkv.device),
        )
    )
    return op


def _pick_bm_qkv(half_rows: int) -> int:
    for cand in (384, 256, 128):
        if half_rows >= cand and half_rows % cand == 0:
            return cand
    raise ValueError(
        "v6e_fused_qkv_qk_norm_neox_rope requires half_rows % 128 == 0, "
        f"got {half_rows}"
    )


def _fused_qkv_qk_norm_rope_parallel_body(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p_ref,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    """Half-batch INT8 qkv_proj + per-head QK-Norm + MXU NeoX M-RoPE.

    Writes the half batch into its rank-ordered row slot of the full output.
    """
    del half_ref  # Used only by BlockSpec index lambdas via scalar prefetch.
    xq = xq_ref[...]
    sx = xs_ref[...][0, :, None]
    sw = sw_ref[...]
    cos_f32 = cos_ref[...].astype(jnp.float32)
    sin_f32 = sin_ref[...].astype(jnp.float32)
    wq_f32 = wq_ref[...].astype(jnp.float32)
    wk_f32 = wk_ref[...].astype(jnp.float32)
    p_mat = p_ref[...]
    dn = (((1,), (0,)), ((), ()))
    inv_d = 1.0 / float(head_dim)

    q_chunk_cols = 1024 if q_dim % 1024 == 0 else head_dim
    use_p256 = (
        p_mat.shape[0] == 2 * head_dim
        and q_chunk_cols % (2 * head_dim) == 0
        and kv_dim % (2 * head_dim) == 0
    )
    if use_p256:
        cos2 = jnp.concatenate([cos_f32, cos_f32], axis=-1)
        sin2 = jnp.concatenate([sin_f32, sin_f32], axis=-1)
        pairs_per_chunk = q_chunk_cols // (2 * head_dim)
        for g in range(q_dim // q_chunk_cols):
            c0 = g * q_chunk_cols
            sl_g = slice(c0, c0 + q_chunk_cols)
            dot_i32 = jax.lax.dot_general(
                xq, w_ref[:, sl_g], dn, preferred_element_type=jnp.int32
            )
            q_chunk = (dot_i32.astype(jnp.float32) * sx * sw[:, sl_g]).astype(
                jnp.bfloat16
            )
            for pair in range(pairs_per_chunk):
                h0 = pair * 2 * head_dim
                x0 = q_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
                inv0 = jax.lax.rsqrt(
                    jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
                )
                y0 = (x0 * inv0 * wq_f32).astype(jnp.bfloat16)
                x1 = q_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
                inv1 = jax.lax.rsqrt(
                    jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
                )
                y1 = (x1 * inv1 * wq_f32).astype(jnp.bfloat16)
                y2 = jnp.concatenate([y0, y1], axis=-1)
                sw2 = jnp.dot(y2, p_mat, preferred_element_type=jnp.float32)
                q_out_ref[:, c0 + h0 : c0 + h0 + 2 * head_dim] = (
                    y2.astype(jnp.float32) * cos2 + sw2 * sin2
                ).astype(q_out_ref.dtype)
        kv_sl = slice(q_dim, q_dim + 2 * kv_dim)
        dot_kv = jax.lax.dot_general(
            xq, w_ref[:, kv_sl], dn, preferred_element_type=jnp.int32
        )
        kv_chunk = (dot_kv.astype(jnp.float32) * sx * sw[:, kv_sl]).astype(jnp.bfloat16)
        for pair in range(kv_dim // (2 * head_dim)):
            h0 = pair * 2 * head_dim
            x0 = kv_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
            inv0 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
            )
            y0 = (x0 * inv0 * wk_f32).astype(jnp.bfloat16)
            x1 = kv_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
            inv1 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
            )
            y1 = (x1 * inv1 * wk_f32).astype(jnp.bfloat16)
            y2 = jnp.concatenate([y0, y1], axis=-1)
            sw2 = jnp.dot(y2, p_mat, preferred_element_type=jnp.float32)
            k_out_ref[:, h0 : h0 + 2 * head_dim] = (
                y2.astype(jnp.float32) * cos2 + sw2 * sin2
            ).astype(k_out_ref.dtype)
        v_out_ref[...] = kv_chunk[:, kv_dim : 2 * kv_dim]
        return

    heads_per_chunk = q_chunk_cols // head_dim
    for g in range(q_dim // q_chunk_cols):
        c0 = g * q_chunk_cols
        sl_g = slice(c0, c0 + q_chunk_cols)
        dot_i32 = jax.lax.dot_general(
            xq, w_ref[:, sl_g], dn, preferred_element_type=jnp.int32
        )
        q_chunk = (dot_i32.astype(jnp.float32) * sx * sw[:, sl_g]).astype(jnp.bfloat16)
        for h in range(heads_per_chunk):
            h_sl = slice(h * head_dim, (h + 1) * head_dim)
            o_sl = slice(c0 + h * head_dim, c0 + (h + 1) * head_dim)
            x = q_chunk[:, h_sl].astype(jnp.float32)
            inv_rms = jax.lax.rsqrt(
                jnp.sum(jnp.square(x), axis=-1, keepdims=True) * inv_d + eps
            )
            y = (x * inv_rms * wq_f32).astype(jnp.bfloat16)
            swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
            q_out_ref[:, o_sl] = (
                y.astype(jnp.float32) * cos_f32 + swapped * sin_f32
            ).astype(q_out_ref.dtype)

    kv_sl = slice(q_dim, q_dim + 2 * kv_dim)
    dot_kv = jax.lax.dot_general(
        xq, w_ref[:, kv_sl], dn, preferred_element_type=jnp.int32
    )
    kv_chunk = (dot_kv.astype(jnp.float32) * sx * sw[:, kv_sl]).astype(jnp.bfloat16)
    num_kv_heads = kv_dim // head_dim
    for h in range(num_kv_heads):
        h_sl = slice(h * head_dim, (h + 1) * head_dim)
        x = kv_chunk[:, h_sl].astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(
            jnp.sum(jnp.square(x), axis=-1, keepdims=True) * inv_d + eps
        )
        y = (x * inv_rms * wk_f32).astype(jnp.bfloat16)
        swapped = jnp.dot(y, p_mat, preferred_element_type=jnp.float32)
        k_out_ref[:, h_sl] = (
            y.astype(jnp.float32) * cos_f32 + swapped * sin_f32
        ).astype(k_out_ref.dtype)
    v_out_ref[...] = kv_chunk[:, kv_dim : 2 * kv_dim]


def _fused_qkv_qk_norm_rope_headmajor_body(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p256_ref,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    """Half-batch INT8 qkv_proj + QK-Norm + P_256 NeoX M-RoPE, head-major output.

    Q is written as (num_kv_heads, heads_per_kv, M, head_dim) and K/V as
    (num_kv_heads, M, head_dim).
    """
    del half_ref
    xq = xq_ref[...]
    sx = xs_ref[...][0, :, None]
    sw = sw_ref[...]
    cos1 = cos_ref[...].astype(jnp.float32)
    sin1 = sin_ref[...].astype(jnp.float32)
    cos2 = jnp.concatenate([cos1, cos1], axis=-1)
    sin2 = jnp.concatenate([sin1, sin1], axis=-1)
    wq_f32 = wq_ref[...].astype(jnp.float32)
    wk_f32 = wk_ref[...].astype(jnp.float32)
    p256 = p256_ref[...]
    dn = (((1,), (0,)), ((), ()))
    inv_d = 1.0 / float(head_dim)
    num_kv_heads = kv_dim // head_dim
    heads_per_kv = (q_dim // head_dim) // num_kv_heads
    q_group_cols = heads_per_kv * head_dim

    for g in range(num_kv_heads):
        c0 = g * q_group_cols
        sl_g = slice(c0, c0 + q_group_cols)
        dot_i32 = jax.lax.dot_general(
            xq, w_ref[:, sl_g], dn, preferred_element_type=jnp.int32
        )
        q_chunk = (dot_i32.astype(jnp.float32) * sx * sw[:, sl_g]).astype(jnp.bfloat16)
        for pair in range(heads_per_kv // 2):
            h0 = pair * 2 * head_dim
            x0 = q_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
            inv0 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
            )
            y0 = (x0 * inv0 * wq_f32).astype(jnp.bfloat16)
            x1 = q_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
            inv1 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
            )
            y1 = (x1 * inv1 * wq_f32).astype(jnp.bfloat16)
            y2 = jnp.concatenate([y0, y1], axis=-1)
            sw2 = jnp.dot(y2, p256, preferred_element_type=jnp.float32)
            r2 = (y2.astype(jnp.float32) * cos2 + sw2 * sin2).astype(q_out_ref.dtype)
            q_out_ref[g, pair * 2, :, :] = r2[:, 0:head_dim]
            q_out_ref[g, pair * 2 + 1, :, :] = r2[:, head_dim : 2 * head_dim]

    kv_sl = slice(q_dim, q_dim + 2 * kv_dim)
    dot_kv = jax.lax.dot_general(
        xq, w_ref[:, kv_sl], dn, preferred_element_type=jnp.int32
    )
    kv_chunk = (dot_kv.astype(jnp.float32) * sx * sw[:, kv_sl]).astype(jnp.bfloat16)
    for pair in range(num_kv_heads // 2):
        h0 = pair * 2 * head_dim
        x0 = kv_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
        inv0 = jax.lax.rsqrt(
            jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
        )
        y0 = (x0 * inv0 * wk_f32).astype(jnp.bfloat16)
        x1 = kv_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
        inv1 = jax.lax.rsqrt(
            jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
        )
        y1 = (x1 * inv1 * wk_f32).astype(jnp.bfloat16)
        y2 = jnp.concatenate([y0, y1], axis=-1)
        sw2 = jnp.dot(y2, p256, preferred_element_type=jnp.float32)
        r2 = (y2.astype(jnp.float32) * cos2 + sw2 * sin2).astype(k_out_ref.dtype)
        k_out_ref[pair * 2, :, :] = r2[:, 0:head_dim]
        k_out_ref[pair * 2 + 1, :, :] = r2[:, head_dim : 2 * head_dim]
    for h in range(num_kv_heads):
        v_out_ref[h, :, :] = kv_chunk[
            :, kv_dim + h * head_dim : kv_dim + (h + 1) * head_dim
        ]


def _fused_qkv_qk_norm_rope_headmajor_alias(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p256_ref,
    _q_in,
    _k_in,
    _v_in,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    _fused_qkv_qk_norm_rope_headmajor_body(
        half_ref,
        xq_ref,
        xs_ref,
        w_ref,
        sw_ref,
        wq_ref,
        wk_ref,
        cos_ref,
        sin_ref,
        p256_ref,
        q_out_ref,
        k_out_ref,
        v_out_ref,
        eps=eps,
        q_dim=q_dim,
        kv_dim=kv_dim,
        head_dim=head_dim,
    )


def _fused_qkv_qk_norm_rope_parallel_alias(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p_ref,
    _q_in,
    _k_in,
    _v_in,
    q_out_ref,
    k_out_ref,
    v_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    _fused_qkv_qk_norm_rope_parallel_body(
        half_ref,
        xq_ref,
        xs_ref,
        w_ref,
        sw_ref,
        wq_ref,
        wk_ref,
        cos_ref,
        sin_ref,
        p_ref,
        q_out_ref,
        k_out_ref,
        v_out_ref,
        eps=eps,
        q_dim=q_dim,
        kv_dim=kv_dim,
        head_dim=head_dim,
    )


def _fused_qkv_qk_norm_rope_alloc_jax(
    xq_half: jax.Array,  # [M/2, K] int8
    xs_half: jax.Array,  # [M/2, 1] float32
    w_qkv: jax.Array,  # [K, q_dim + 2*kv_dim] int8
    sw_qkv: jax.Array,  # [q_dim + 2*kv_dim] float32
    wq: jax.Array,  # [head_dim] bf16
    wk: jax.Array,  # [head_dim] bf16
    cos_full: jax.Array,  # [M, head_dim] bf16/f32
    sin_full: jax.Array,  # [M, head_dim] bf16/f32
    rank: jax.Array,  # [1] int32 (0 or 1)
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m_half, k_in = xq_half.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total)
    m_full = m_half * 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = xs_half.astype(jnp.float32).reshape(1, m_half)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    q_chunk_cols = 1024 if q_dim % 1024 == 0 else head_dim
    use_p256 = q_chunk_cols % (2 * head_dim) == 0 and kv_dim % (2 * head_dim) == 0
    p_dim = 2 * head_dim if use_p256 else head_dim
    p_bf16 = jnp.asarray(
        _neox_swap_matrix_256(head_dim) if use_p256 else _neox_swap_matrix(head_dim),
        dtype=jnp.bfloat16,
    )
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_parallel_body,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((m_full, q_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, kv_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, kv_dim), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((p_dim, p_dim), lambda i, h: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((bm, q_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, kv_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, kv_dim), lambda i, h: (i + h[0] * nb, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_qknorm_rope_alloc_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        rank.reshape(1).astype(jnp.int32),
        xq_half,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p_bf16,
    )


def _fused_qkv_qk_norm_rope_inplace_zs_jax(
    ag_q: jax.Array,  # [M, K] int8 (full all-gather output; zero index_select copy)
    ag_s: jax.Array,  # [M] or [M, 1] float32 (full all-gather output)
    w_qkv: jax.Array,  # [K, q_dim + 2*kv_dim] int8
    sw_qkv: jax.Array,  # [q_dim + 2*kv_dim] float32
    wq: jax.Array,  # [head_dim] bf16
    wk: jax.Array,  # [head_dim] bf16
    cos_full: jax.Array,  # [M, head_dim] bf16/f32
    sin_full: jax.Array,  # [M, head_dim] bf16/f32
    rank: jax.Array,  # [1] int32 (0 or 1; reads & writes peer slot 1 - rank)
    q_buf: jax.Array,  # [M, q_dim] bf16 (donated/aliased)
    k_buf: jax.Array,  # [M, kv_dim] bf16 (donated/aliased)
    v_buf: jax.Array,  # [M, kv_dim] bf16 (donated/aliased)
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m_full, k_in = ag_q.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total) and m_full % 2 == 0
    m_half = m_full // 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = ag_s.astype(jnp.float32).reshape(1, m_full)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    q_chunk_cols = 1024 if q_dim % 1024 == 0 else head_dim
    use_p256 = q_chunk_cols % (2 * head_dim) == 0 and kv_dim % (2 * head_dim) == 0
    p_dim = 2 * head_dim if use_p256 else head_dim
    p_bf16 = jnp.asarray(
        _neox_swap_matrix_256(head_dim) if use_p256 else _neox_swap_matrix(head_dim),
        dtype=jnp.bfloat16,
    )
    peer_rank = jnp.int32(1) - rank.reshape(1).astype(jnp.int32)
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_parallel_alias,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((m_full, q_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, kv_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, kv_dim), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i + h[0] * nb)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((p_dim, p_dim), lambda i, h: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec((bm, q_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, kv_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, kv_dim), lambda i, h: (i + h[0] * nb, 0)),
            ),
        ),
        input_output_aliases={10: 0, 11: 1, 12: 2},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_qknorm_rope_inplace_zs_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        peer_rank,
        ag_q,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p_bf16,
        q_buf,
        k_buf,
        v_buf,
    )


def _fused_qkv_qk_norm_rope_headmajor_alloc_jax(
    xq_half: jax.Array,
    xs_half: jax.Array,
    w_qkv: jax.Array,
    sw_qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos_full: jax.Array,
    sin_full: jax.Array,
    rank: jax.Array,
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m_half, k_in = xq_half.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total)
    num_kv_heads = kv_dim // head_dim
    heads_per_kv = (q_dim // head_dim) // num_kv_heads
    assert num_kv_heads % 2 == 0 and heads_per_kv % 2 == 0
    m_full = m_half * 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = xs_half.astype(jnp.float32).reshape(1, m_half)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    p256 = jnp.asarray(_neox_swap_matrix_256(head_dim), dtype=jnp.bfloat16)
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_headmajor_body,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct(
                (num_kv_heads, heads_per_kv, m_full, head_dim), jnp.bfloat16
            ),
            jax.ShapeDtypeStruct((num_kv_heads, m_full, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_kv_heads, m_full, head_dim), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((2 * head_dim, 2 * head_dim), lambda i, h: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec(
                    (num_kv_heads, heads_per_kv, bm, head_dim),
                    lambda i, h: (0, 0, i + h[0] * nb, 0),
                ),
                pl.BlockSpec(
                    (num_kv_heads, bm, head_dim), lambda i, h: (0, i + h[0] * nb, 0)
                ),
                pl.BlockSpec(
                    (num_kv_heads, bm, head_dim), lambda i, h: (0, i + h[0] * nb, 0)
                ),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_hm_alloc_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        rank.reshape(1).astype(jnp.int32),
        xq_half,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p256,
    )


def _fused_qkv_qk_norm_rope_headmajor_inplace_zs_jax(
    ag_q: jax.Array,  # [M, K] int8 (full all-gather output)
    ag_s: jax.Array,  # [M] or [M, 1] float32 (full all-gather output)
    w_qkv: jax.Array,
    sw_qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos_full: jax.Array,
    sin_full: jax.Array,
    rank: jax.Array,
    q_buf: jax.Array,
    k_buf: jax.Array,
    v_buf: jax.Array,
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Peer half of the head-major QKV op, read in place from the all-gather."""
    m_full, k_in = ag_q.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total)
    num_kv_heads = kv_dim // head_dim
    heads_per_kv = (q_dim // head_dim) // num_kv_heads
    assert num_kv_heads % 2 == 0 and heads_per_kv % 2 == 0
    assert m_full % 2 == 0
    m_half = m_full // 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = ag_s.astype(jnp.float32).reshape(1, m_full)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    p256 = jnp.asarray(_neox_swap_matrix_256(head_dim), dtype=jnp.bfloat16)
    peer_rank = jnp.int32(1) - rank.reshape(1).astype(jnp.int32)
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_headmajor_alias,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct(
                (num_kv_heads, heads_per_kv, m_full, head_dim), jnp.bfloat16
            ),
            jax.ShapeDtypeStruct((num_kv_heads, m_full, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_kv_heads, m_full, head_dim), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i + h[0] * nb)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((2 * head_dim, 2 * head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec(
                    (num_kv_heads, heads_per_kv, bm, head_dim),
                    lambda i, h: (0, 0, i + h[0] * nb, 0),
                ),
                pl.BlockSpec(
                    (num_kv_heads, bm, head_dim), lambda i, h: (0, i + h[0] * nb, 0)
                ),
                pl.BlockSpec(
                    (num_kv_heads, bm, head_dim), lambda i, h: (0, i + h[0] * nb, 0)
                ),
            ),
        ),
        input_output_aliases={10: 0, 11: 1, 12: 2},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_hm_inplace_zs_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        peer_rank,
        ag_q,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p256,
        q_buf,
        k_buf,
        v_buf,
    )


@functools.cache
def _get_fused_qkv_qk_norm_neox_rope_alloc_op(
    k_dim: int, q_dim: int, kv_dim: int, head_dim: int, eps: float
):
    """Build the op computing the own half of the TP=2 fused QKV+QK-Norm+RoPE."""
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    suffix = f"k{k_dim}_q{q_dim}_kv{kv_dim}_d{head_dim}_e{eps_tag}"
    op_alloc = torch_pallas.jax_op(
        f"pallas::v6e_qkv_qknorm_rope_alloc_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_alloc_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
    )
    op_alloc.register_fake(
        lambda xq, xs, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank: (
            torch.empty(
                (xq.shape[0] * 2, q_dim), dtype=torch.bfloat16, device=xq.device
            ),
            torch.empty(
                (xq.shape[0] * 2, kv_dim), dtype=torch.bfloat16, device=xq.device
            ),
            torch.empty(
                (xq.shape[0] * 2, kv_dim), dtype=torch.bfloat16, device=xq.device
            ),
        )
    )
    return op_alloc


@functools.cache
def get_v6e_fused_qkv_qk_norm_neox_rope_zs_ops(
    k_dim: int, q_dim: int, kv_dim: int, head_dim: int, eps: float
):
    """Build (alloc_op, inplace_zs_op).

    The in-place op reads the full [M, K] ag_q / [M] ag_s all-gather outputs
    directly, without slicing out the peer half.
    """
    op_alloc = _get_fused_qkv_qk_norm_neox_rope_alloc_op(
        k_dim, q_dim, kv_dim, head_dim, eps
    )
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    suffix = f"k{k_dim}_q{q_dim}_kv{kv_dim}_d{head_dim}_e{eps_tag}"
    op_inplace_zs = torch_pallas.jax_op(
        f"pallas::v6e_qkv_qknorm_rope_inplace_zs_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_inplace_zs_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
        donate_argnums=(9, 10, 11),
    )
    op_inplace_zs.register_fake(
        lambda ag_q,
        ag_s,
        w_qkv,
        sw_qkv,
        wq,
        wk,
        cos_full,
        sin_full,
        rank,
        q_buf,
        k_buf,
        v_buf: (
            torch.empty_like(q_buf),
            torch.empty_like(k_buf),
            torch.empty_like(v_buf),
        )
    )
    return op_alloc, op_inplace_zs


@functools.cache
def get_v6e_fused_qkv_qk_norm_neox_rope_headmajor_ops(
    k_dim: int, q_dim: int, kv_dim: int, head_dim: int, eps: float
):
    """Build (alloc_hm, inplace_hm_zs) emitting head-major Q/K/V."""
    num_kv_heads = kv_dim // head_dim
    heads_per_kv = (q_dim // head_dim) // num_kv_heads
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    suffix = f"k{k_dim}_q{q_dim}_kv{kv_dim}_d{head_dim}_e{eps_tag}"
    op_alloc = torch_pallas.jax_op(
        f"pallas::v6e_qkv_hm_alloc_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_headmajor_alloc_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
    )
    op_alloc.register_fake(
        lambda xq, xs, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank: (
            torch.empty(
                (num_kv_heads, heads_per_kv, xq.shape[0] * 2, head_dim),
                dtype=torch.bfloat16,
                device=xq.device,
            ),
            torch.empty(
                (num_kv_heads, xq.shape[0] * 2, head_dim),
                dtype=torch.bfloat16,
                device=xq.device,
            ),
            torch.empty(
                (num_kv_heads, xq.shape[0] * 2, head_dim),
                dtype=torch.bfloat16,
                device=xq.device,
            ),
        )
    )
    op_inplace_zs = torch_pallas.jax_op(
        f"pallas::v6e_qkv_hm_inplace_zs_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_headmajor_inplace_zs_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
        donate_argnums=(9, 10, 11),
    )
    op_inplace_zs.register_fake(
        lambda ag_q,
        ag_s,
        w_qkv,
        sw_qkv,
        wq,
        wk,
        cos_full,
        sin_full,
        rank,
        q_buf,
        k_buf,
        v_buf: (
            torch.empty_like(q_buf),
            torch.empty_like(k_buf),
            torch.empty_like(v_buf),
        )
    )
    return op_alloc, op_inplace_zs


def _fused_qkv_qk_norm_rope_fp8kv_body(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p256_ref,
    q_out_ref,
    kv_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    del half_ref
    xq = xq_ref[...]
    sx = xs_ref[...][0, :, None]
    sw = sw_ref[...]
    cos1 = cos_ref[...].astype(jnp.float32)
    sin1 = sin_ref[...].astype(jnp.float32)
    cos2 = jnp.concatenate([cos1, cos1], axis=-1)
    sin2 = jnp.concatenate([sin1, sin1], axis=-1)
    wq_f32 = wq_ref[...].astype(jnp.float32)
    wk_f32 = wk_ref[...].astype(jnp.float32)
    p256 = p256_ref[...]
    dn = (((1,), (0,)), ((), ()))
    inv_d = 1.0 / float(head_dim)
    for g in range(q_dim // 1024):
        c0 = g * 1024
        sl_g = slice(c0, c0 + 1024)
        dot_i32 = jax.lax.dot_general(
            xq, w_ref[:, sl_g], dn, preferred_element_type=jnp.int32
        )
        q_chunk = (dot_i32.astype(jnp.float32) * sx * sw[:, sl_g]).astype(jnp.bfloat16)
        for pair in range(1024 // (2 * head_dim)):
            h0 = pair * 2 * head_dim
            x0 = q_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
            inv0 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
            )
            y0 = (x0 * inv0 * wq_f32).astype(jnp.bfloat16)
            x1 = q_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
            inv1 = jax.lax.rsqrt(
                jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
            )
            y1 = (x1 * inv1 * wq_f32).astype(jnp.bfloat16)
            y2 = jnp.concatenate([y0, y1], axis=-1)
            sw2 = jnp.dot(y2, p256, preferred_element_type=jnp.float32)
            r2 = (y2.astype(jnp.float32) * cos2 + sw2 * sin2).astype(jnp.bfloat16)
            q_out_ref[:, c0 + h0 : c0 + h0 + 2 * head_dim] = r2
    kv_sl = slice(q_dim, q_dim + 2 * kv_dim)
    dot_kv = jax.lax.dot_general(
        xq, w_ref[:, kv_sl], dn, preferred_element_type=jnp.int32
    )
    kv_chunk = (dot_kv.astype(jnp.float32) * sx * sw[:, kv_sl]).astype(jnp.bfloat16)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    fp8_min = float(jnp.finfo(jnp.float8_e4m3fn).min)
    for pair in range(kv_dim // (2 * head_dim)):
        h0 = pair * 2 * head_dim
        x0 = kv_chunk[:, h0 : h0 + head_dim].astype(jnp.float32)
        inv0 = jax.lax.rsqrt(
            jnp.sum(jnp.square(x0), axis=-1, keepdims=True) * inv_d + eps
        )
        y0 = (x0 * inv0 * wk_f32).astype(jnp.bfloat16)
        x1 = kv_chunk[:, h0 + head_dim : h0 + 2 * head_dim].astype(jnp.float32)
        inv1 = jax.lax.rsqrt(
            jnp.sum(jnp.square(x1), axis=-1, keepdims=True) * inv_d + eps
        )
        y1 = (x1 * inv1 * wk_f32).astype(jnp.bfloat16)
        y2 = jnp.concatenate([y0, y1], axis=-1)
        sw2 = jnp.dot(y2, p256, preferred_element_type=jnp.float32)
        k_r2 = (
            (y2.astype(jnp.float32) * cos2 + sw2 * sin2)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        v_r2 = kv_chunk[:, kv_dim + h0 : kv_dim + h0 + 2 * head_dim].astype(jnp.float32)
        kv4 = jnp.stack(
            [k_r2[:, :head_dim], v_r2[:, :head_dim], k_r2[:, head_dim:], v_r2[:, head_dim:]],
            axis=1,
        )
        kv_out_ref[:, pair, :, :] = jnp.clip(kv4, fp8_min, fp8_max).astype(
            jnp.float8_e4m3fn
        )


def _fused_qkv_qk_norm_rope_fp8kv_alias(
    half_ref,
    xq_ref,
    xs_ref,
    w_ref,
    sw_ref,
    wq_ref,
    wk_ref,
    cos_ref,
    sin_ref,
    p256_ref,
    _q_in_ref,
    _kv_in_ref,
    q_out_ref,
    kv_out_ref,
    *,
    eps: float,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
) -> None:
    del _q_in_ref, _kv_in_ref
    _fused_qkv_qk_norm_rope_fp8kv_body(
        half_ref,
        xq_ref,
        xs_ref,
        w_ref,
        sw_ref,
        wq_ref,
        wk_ref,
        cos_ref,
        sin_ref,
        p256_ref,
        q_out_ref,
        kv_out_ref,
        eps=eps,
        q_dim=q_dim,
        kv_dim=kv_dim,
        head_dim=head_dim,
    )


def _fused_qkv_qk_norm_rope_fp8kv_alloc_jax(
    xq_half: jax.Array,
    xs_half: jax.Array,
    w_qkv: jax.Array,
    sw_qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos_full: jax.Array,
    sin_full: jax.Array,
    rank: jax.Array,
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    m_half, k_in = xq_half.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total)
    num_kv_pairs = kv_dim // (2 * head_dim)
    m_full = m_half * 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = xs_half.astype(jnp.float32).reshape(1, m_half)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    p256 = jnp.asarray(_neox_swap_matrix_256(head_dim), dtype=jnp.bfloat16)
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_fp8kv_body,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((m_full, q_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, num_kv_pairs, 4, head_dim), jnp.float8_e4m3fn),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((2 * head_dim, 2 * head_dim), lambda i, h: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((bm, q_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, num_kv_pairs, 4, head_dim), lambda i, h: (i + h[0] * nb, 0, 0, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_fp8kv_alloc_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        rank.reshape(1).astype(jnp.int32),
        xq_half,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p256,
    )


def _fused_qkv_qk_norm_rope_fp8kv_inplace_zs_jax(
    ag_q: jax.Array,
    ag_s: jax.Array,
    w_qkv: jax.Array,
    sw_qkv: jax.Array,
    wq: jax.Array,
    wk: jax.Array,
    cos_full: jax.Array,
    sin_full: jax.Array,
    rank: jax.Array,
    q_buf: jax.Array,
    kv_buf: jax.Array,
    *,
    k_dim: int,
    q_dim: int,
    kv_dim: int,
    head_dim: int,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    m_full, k_in = ag_q.shape
    n_total = q_dim + 2 * kv_dim
    assert k_in == k_dim and w_qkv.shape == (k_dim, n_total) and m_full % 2 == 0
    num_kv_pairs = kv_dim // (2 * head_dim)
    m_half = m_full // 2
    bm = _pick_bm_qkv(m_half)
    nb = m_half // bm
    xs1 = ag_s.astype(jnp.float32).reshape(1, m_full)
    sw2 = sw_qkv.astype(jnp.float32).reshape(1, n_total)
    p256 = jnp.asarray(_neox_swap_matrix_256(head_dim), dtype=jnp.bfloat16)
    peer_rank = jnp.int32(1) - rank.reshape(1).astype(jnp.int32)
    return pl.pallas_call(
        functools.partial(
            _fused_qkv_qk_norm_rope_fp8kv_alias,
            eps=eps,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((m_full, q_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((m_full, num_kv_pairs, 4, head_dim), jnp.float8_e4m3fn),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((1, bm), lambda i, h: (0, i + h[0] * nb)),
                pl.BlockSpec((k_dim, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, n_total), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((1, head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, head_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((2 * head_dim, 2 * head_dim), lambda i, h: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec((bm, q_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, num_kv_pairs, 4, head_dim), lambda i, h: (i + h[0] * nb, 0, 0, 0)),
            ),
        ),
        input_output_aliases={10: 0, 11: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_qkv_fp8kv_inplace_zs_m{m_full}_k{k_dim}_n{n_total}_b{bm}",
    )(
        peer_rank,
        ag_q,
        xs1,
        w_qkv,
        sw2,
        wq.reshape(1, head_dim),
        wk.reshape(1, head_dim),
        cos_full,
        sin_full,
        p256,
        q_buf,
        kv_buf,
    )


@functools.cache
def get_v6e_fused_qkv_qk_norm_neox_rope_fp8kv_ops(
    k_dim: int, q_dim: int, kv_dim: int, head_dim: int, eps: float
):
    """Build (alloc_fp8kv, inplace_fp8kv_zs) emitting 2D bf16 Q and packed fp8 KV."""
    num_kv_pairs = kv_dim // (2 * head_dim)
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    suffix = f"k{k_dim}_q{q_dim}_kv{kv_dim}_d{head_dim}_e{eps_tag}"
    op_alloc = torch_pallas.jax_op(
        f"pallas::v6e_qkv_fp8kv_alloc_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_fp8kv_alloc_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
    )
    op_alloc.register_fake(
        lambda xq, xs, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank: (
            torch.empty((xq.shape[0] * 2, q_dim), dtype=torch.bfloat16, device=xq.device),
            torch.empty(
                (xq.shape[0] * 2, num_kv_pairs, 4, head_dim),
                dtype=torch.float8_e4m3fn,
                device=xq.device,
            ),
        )
    )
    op_inplace_zs = torch_pallas.jax_op(
        f"pallas::v6e_qkv_fp8kv_inplace_zs_{suffix}",
        functools.partial(
            _fused_qkv_qk_norm_rope_fp8kv_inplace_zs_jax,
            k_dim=k_dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            head_dim=head_dim,
            eps=eps,
        ),
        donate_argnums=(9, 10),
    )
    op_inplace_zs.register_fake(
        lambda ag_q, ag_s, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank, q_buf, kv_buf: (
            torch.empty_like(q_buf),
            torch.empty_like(kv_buf),
        )
    )
    return op_alloc, op_inplace_zs

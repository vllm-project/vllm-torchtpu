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
"""Fused residual add + RMSNorm + per-row INT8 quantization Pallas kernels (v6e)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas as torch_pallas

_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _fused_add_rmsnorm_quant_kernel(
    x_ref,
    res_ref,
    w_ref,
    res_out_ref,
    xq_out_ref,
    xs_out_ref,
    *,
    eps: float,
    hidden_dim: int,
) -> None:
    """Matches ir_ops.fused_add_rms_norm followed by _quantize_per_row_int8."""
    # 1. FP32 residual add rounded to activation dtype (bf16), as in ir_ops.
    res_new = (
        x_ref[...].astype(jnp.float32) + res_ref[...].astype(jnp.float32)
    ).astype(res_out_ref.dtype)
    res_out_ref[...] = res_new

    # 2. Normalize the rounded sum in FP32, multiply weight in FP32, cast to bf16.
    r_f32 = res_new.astype(jnp.float32)
    inv_d = 1.0 / float(hidden_dim)
    inv_rms = jax.lax.rsqrt(
        jnp.sum(jnp.square(r_f32), axis=-1, keepdims=True) * inv_d + eps
    )
    h_bf16 = (r_f32 * inv_rms * w_ref[...].astype(jnp.float32)).astype(
        res_out_ref.dtype
    )

    # 3. Symmetric per-row INT8 quantization with FP32 scale
    # (matches _quantize_per_row_int8).
    h_f32 = h_bf16.astype(jnp.float32)
    amax = jnp.max(jnp.abs(h_f32), axis=-1)
    zero = amax == 0.0
    scale = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
    scale_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
    xq = jnp.clip(jnp.round(h_f32 * scale_inv[:, None]), -127.0, 127.0).astype(jnp.int8)
    xq_out_ref[...] = xq
    xs_out_ref[...] = jnp.broadcast_to(scale[None, :], (8, scale.shape[0]))


def _pick_bm(rows: int) -> int:
    # bm=384 on (5760, 5120) -> 15 exact tiles, ~33.8 MiB VMEM (zero spills).
    for cand in (384, 256, 128):
        if rows >= cand and rows % cand == 0:
            return cand
    raise ValueError(
        f"v6e_fused_add_rmsnorm_quant requires rows % 128 == 0, got {rows}"
    )


def _fused_add_rmsnorm_quant_jax(
    x: jax.Array,  # [M, H] bf16
    res: jax.Array,  # [M, H] bf16
    w: jax.Array,  # [H] bf16
    *,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rows, hidden_dim = x.shape
    bm = _pick_bm(rows)
    res_out, xq_out, xs_8m = pl.pallas_call(
        functools.partial(
            _fused_add_rmsnorm_quant_kernel, eps=eps, hidden_dim=hidden_dim
        ),
        grid=(rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden_dim), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((8, bm), lambda i: (0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden_dim), x.dtype),
            jax.ShapeDtypeStruct((rows, hidden_dim), jnp.int8),
            jax.ShapeDtypeStruct((8, rows), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_add_rmsnorm_q8_m{rows}_h{hidden_dim}_b{bm}",
    )(x, res, w.reshape(1, hidden_dim))
    return res_out, xq_out, xs_8m[0, :, None]


@functools.cache
def get_v6e_fused_add_rmsnorm_quant_op(hidden_dim: int, eps: float):
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    op_name = f"pallas::v6e_add_rmsnorm_q8_h{hidden_dim}_e{eps_tag}"
    op = torch_pallas.jax_op(
        op_name,
        functools.partial(_fused_add_rmsnorm_quant_jax, eps=eps),
    )
    op.register_fake(
        lambda x, res, w: (
            torch.empty_like(x),
            torch.empty(x.shape, dtype=torch.int8, device=x.device),
            torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
        )
    )
    return op


def _fused_add3_rmsnorm_quant_sub32_kernel(
    a_ref,
    b_ref,
    res_ref,
    w_ref,
    res_out_ref,
    xq_out_ref,
    xs_out_ref,
    *,
    eps: float,
    hidden_dim: int,
    bm: int,
) -> None:
    """3-input Add + RMSNorm + INT8 quant, processed in 32-row sub-tiles.

    Sub-tiling keeps the FP32 temporaries small so VMEM use does not grow with bm.
    """
    w_f32 = w_ref[...].astype(jnp.float32)
    inv_d = jnp.float32(1.0 / float(hidden_dim))
    eps_f32 = jnp.float32(eps)
    sub_m = 32 if bm >= 32 and bm % 32 == 0 else bm
    scales = []
    for sm in range(bm // sub_m):
        ms = slice(sm * sub_m, (sm + 1) * sub_m)
        ab = (
            a_ref[ms, :].astype(jnp.float32) + b_ref[ms, :].astype(jnp.float32)
        ).astype(res_out_ref.dtype)
        res_new = (ab.astype(jnp.float32) + res_ref[ms, :].astype(jnp.float32)).astype(
            res_out_ref.dtype
        )
        res_out_ref[ms, :] = res_new

        r_f32 = res_new.astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(
            jnp.sum(jnp.square(r_f32), axis=-1, keepdims=True) * inv_d + eps_f32
        )
        h_bf16 = (r_f32 * inv_rms * w_f32).astype(res_out_ref.dtype)

        h_f32 = h_bf16.astype(jnp.float32)
        amax = jnp.max(jnp.abs(h_f32), axis=-1)
        zero = amax == 0.0
        scale = jnp.where(zero, jnp.float32(1.0), amax * jnp.float32(1.0 / 127.0))
        scale_inv = jnp.where(zero, jnp.float32(0.0), jnp.float32(127.0) / amax)
        xq_out_ref[ms, :] = jnp.clip(
            jnp.round(h_f32 * scale_inv[:, None]), -127.0, 127.0
        ).astype(jnp.int8)
        scales.append(scale)
    scale_all = scales[0] if len(scales) == 1 else jnp.concatenate(scales, axis=0)
    xs_out_ref[...] = jnp.broadcast_to(scale_all[None, :], (8, bm))


def _fused_add3_zs_rmsnorm_quant_kernel(
    half_ref,
    a_ref,
    b_ref,
    res_ref,
    w_ref,
    res_out_ref,
    xq_out_ref,
    xs_out_ref,
    *,
    eps: float,
    hidden_dim: int,
    bm: int,
) -> None:
    """3-input Add + RMSNorm + INT8 quant reading b's half from the full buffer.

    The half index comes in via scalar prefetch and is used by the BlockSpec.
    """
    del half_ref  # Used only by BlockSpec index lambda via scalar prefetch.
    _fused_add3_rmsnorm_quant_sub32_kernel(
        a_ref,
        b_ref,
        res_ref,
        w_ref,
        res_out_ref,
        xq_out_ref,
        xs_out_ref,
        eps=eps,
        hidden_dim=hidden_dim,
        bm=bm,
    )


def _fused_add3_rmsnorm_quant_jax(
    a: jax.Array,
    b: jax.Array,
    res: jax.Array,
    w: jax.Array,
    *,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rows, hidden_dim = a.shape
    bm = 128 if rows >= 128 and rows % 128 == 0 else _pick_bm(rows)
    res_out, xq_out, xs_8m = pl.pallas_call(
        functools.partial(
            _fused_add3_rmsnorm_quant_sub32_kernel,
            eps=eps,
            hidden_dim=hidden_dim,
            bm=bm,
        ),
        grid=(rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden_dim), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden_dim), lambda i: (i, 0)),
            pl.BlockSpec((8, bm), lambda i: (0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden_dim), a.dtype),
            jax.ShapeDtypeStruct((rows, hidden_dim), jnp.int8),
            jax.ShapeDtypeStruct((8, rows), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_add3_rmsnorm_q8_m{rows}_h{hidden_dim}_b{bm}",
    )(a, b, res, w.reshape(1, hidden_dim))
    return res_out, xq_out, xs_8m[0, :, None]


def _fused_add3_zs_rmsnorm_quant_jax(
    a: jax.Array,
    b_full: jax.Array,
    res: jax.Array,
    w: jax.Array,
    half_idx: jax.Array,
    *,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Add3 + RMSNorm + quant reading [2*rows, H] all-gather b_full in place."""
    rows, hidden_dim = a.shape
    assert b_full.shape == (rows * 2, hidden_dim)
    bm = 128 if rows >= 128 and rows % 128 == 0 else _pick_bm(rows)
    nb = rows // bm
    res_out, xq_out, xs_8m = pl.pallas_call(
        functools.partial(
            _fused_add3_zs_rmsnorm_quant_kernel,
            eps=eps,
            hidden_dim=hidden_dim,
            bm=bm,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden_dim), a.dtype),
            jax.ShapeDtypeStruct((rows, hidden_dim), jnp.int8),
            jax.ShapeDtypeStruct((8, rows), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nb,),
            in_specs=[
                pl.BlockSpec((bm, hidden_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((bm, hidden_dim), lambda i, h: (i + h[0] * nb, 0)),
                pl.BlockSpec((bm, hidden_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((1, hidden_dim), lambda i, h: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bm, hidden_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((bm, hidden_dim), lambda i, h: (i, 0)),
                pl.BlockSpec((8, bm), lambda i, h: (0, i)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"v6e_add3_zs_rmsnorm_q8_m{rows}_h{hidden_dim}_b{bm}",
    )(half_idx.reshape(1).astype(jnp.int32), a, b_full, res, w.reshape(1, hidden_dim))
    return res_out, xq_out, xs_8m[0, :, None]


@functools.cache
def get_v6e_fused_add3_rmsnorm_quant_op(hidden_dim: int, eps: float):
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    op_name = f"pallas::v6e_add3_rmsnorm_q8_h{hidden_dim}_e{eps_tag}"
    op = torch_pallas.jax_op(
        op_name,
        functools.partial(_fused_add3_rmsnorm_quant_jax, eps=eps),
    )
    op.register_fake(
        lambda a, b, res, w: (
            torch.empty_like(a),
            torch.empty(a.shape, dtype=torch.int8, device=a.device),
            torch.empty((a.shape[0], 1), dtype=torch.float32, device=a.device),
        )
    )
    return op


@functools.cache
def get_v6e_fused_add3_zeroslice_rmsnorm_quant_op(hidden_dim: int, eps: float):
    eps_tag = str(eps).replace(".", "p").replace("-", "m")
    op_name = f"pallas::v6e_add3_zs_rmsnorm_q8_h{hidden_dim}_e{eps_tag}"
    op = torch_pallas.jax_op(
        op_name,
        functools.partial(_fused_add3_zs_rmsnorm_quant_jax, eps=eps),
    )
    op.register_fake(
        lambda a, b_full, res, w, half_idx: (
            torch.empty_like(a),
            torch.empty(a.shape, dtype=torch.int8, device=a.device),
            torch.empty((a.shape[0], 1), dtype=torch.float32, device=a.device),
        )
    )
    return op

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
"""Pallas VMEM kernels fusing gated norms / sigmoid gates with FP8 row quant.

Two pure FP8 producer+quantization fusions for callers with no bfloat16
consumers:
- ``fused_rmsnorm_gated_fp8_quant``: per-head ``RMSNormGated`` (norm before
  gate) + dynamic per-row FP8 quantization for GDN ``out_proj``.
- ``fused_attn_gate_fp8_quant``: ``attn_out * sigmoid(gate)`` + dynamic per-row
  FP8 quantization for attention ``o_proj``.

Both evaluate the gate/norm in ``float32``, quantize each row via
``quantize_block`` (``kernels/quantized_matmul/util.py``), emit lane-broadcast
``[M, 128]`` scales sliced to ``[:, :1]``, and fall back to XLA below
``min_tokens`` or for unaligned shapes.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul.util import (
    FP8_SCALE_LANES,
    fp8_vmem_limit_bytes,
    quantize_block,
    quantize_tensor,
)
from vllm_torchtpu.kernels.rmsnorm_fp8 import (
    _FP8_M_ALIGN,
)
from vllm_torchtpu.kernels.rmsnorm_fp8 import (
    select_block_m as _shared_select_block_m,
)

GATED_FP8_MIN_TOKENS = 512
# Multi-tile footprint per (bm, k) elem: 10B double-buffered I/O (2*(2+2+1))
# + 12B f32 temporaries + 2B spill headroom = 24B/elem.
_MULTI_TILE_BPE = 24
# Single-tile (grid == 1) footprint per (bm, k) elem: 5B single-buffered I/O
# (2B x/attn + 2B z/gate + 1B fp8 out) + 12B f32 temporaries + 2B headroom = 19B.
_SINGLE_TILE_BPE = 19


def _quant_row_fp8(
    y_f32: jax.Array, quant_dtype: jax.typing.DTypeLike
) -> tuple[jax.Array, jax.Array]:
    q, scale = quantize_block(y_f32, axis=1, target_dtype=quant_dtype)
    s_wide = jnp.broadcast_to(
        scale.astype(jnp.float32), (y_f32.shape[0], FP8_SCALE_LANES)
    )
    return q, s_wide


def select_block_m(
    m: int,
    k: int,
    vmem_capacity_bytes: int,
    *,
    min_tokens: int = GATED_FP8_MIN_TOKENS,
    gamma_bytes: int = 0,
) -> int | None:
    """Pick the largest megacore-friendly ``bm`` fitting 7/8 of VMEM."""
    max_bm = max(32, m // 2) if m >= min_tokens else m
    return _shared_select_block_m(
        m,
        k,
        vmem_capacity_bytes,
        multi_tile_bpe=_MULTI_TILE_BPE,
        single_tile_bpe=_SINGLE_TILE_BPE,
        max_bm=max_bm,
        gamma_bytes=gamma_bytes,
    )


def _rmsnorm_gated_f32(
    x: jax.Array,
    z: jax.Array,
    gamma: jax.Array,
    eps: float,
    use_sigmoid: bool,
) -> jax.Array:
    x_f = x.astype(jnp.float32)
    z_f = z.astype(jnp.float32)
    g_f = gamma.astype(jnp.float32)
    var = jnp.mean(jnp.square(x_f), axis=-1, keepdims=True)
    normed = x_f * jax.lax.rsqrt(var + eps) * g_f
    gate = jax.nn.sigmoid(z_f) if use_sigmoid else jax.nn.silu(z_f)
    return normed * gate


def _rmsnorm_gated_fp8_kernel(
    x_ref,
    z_ref,
    gamma_ref,
    q_ref,
    s_ref,
    *,
    num_heads: int,
    head_dim: int,
    eps: float,
    use_sigmoid: bool,
    quant_dtype: jax.typing.DTypeLike,
) -> None:
    x_3d = x_ref[...].reshape(-1, num_heads, head_dim)
    z_3d = z_ref[...].reshape(-1, num_heads, head_dim)
    y_3d = _rmsnorm_gated_f32(x_3d, z_3d, gamma_ref[...], eps, use_sigmoid)
    y_2d = y_3d.reshape(y_3d.shape[0], num_heads * head_dim)
    q, s_wide = _quant_row_fp8(y_2d, quant_dtype)
    q_ref[...] = q
    s_ref[...] = s_wide


def _xla_rmsnorm_gated_fp8_quant(
    x: jax.Array,
    z: jax.Array,
    gamma: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
    eps: float,
    use_sigmoid: bool,
) -> tuple[jax.Array, jax.Array]:
    m, h, d = x.shape
    y_3d = _rmsnorm_gated_f32(x, z, gamma, eps, use_sigmoid)
    return quantize_tensor(y_3d.reshape(m, h * d), quant_dtype)


def fused_rmsnorm_gated_fp8_quant(
    x: jax.Array,
    z: jax.Array,
    gamma: jax.Array,
    quant_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    eps: float = 1e-6,
    use_sigmoid: bool = False,
    min_tokens: int = GATED_FP8_MIN_TOKENS,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse per-head ``RMSNormGated`` (norm before gate) + FP8 row quant."""
    if (
        x.ndim != 3
        or x.dtype != jnp.bfloat16
        or z.shape != x.shape
        or z.dtype != x.dtype
    ):
        raise ValueError(
            "fused_rmsnorm_gated_fp8_quant expects matching 3D bf16 x, z "
            f"[M, H, D], got x={x.dtype}{x.shape}, z={z.dtype}{z.shape}"
        )
    m, h, d = x.shape
    if gamma.shape != (d,) or gamma.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(
            f"Expected 1D bf16/f32 gamma ({d},), got {gamma.dtype}{gamma.shape}"
        )
    if vmem_capacity_bytes < 0:
        raise ValueError(f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}")
    if vmem_capacity_bytes == 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)

    k = h * d
    bm = (
        select_block_m(
            m,
            k,
            vmem_capacity_bytes,
            min_tokens=min_tokens,
            gamma_bytes=4 * d,
        )
        if m >= min_tokens and d % 128 == 0
        else None
    )
    if bm is None:
        return _xla_rmsnorm_gated_fp8_quant(x, z, gamma, quant_dtype, eps, use_sigmoid)

    assert m % bm == 0 and bm % _FP8_M_ALIGN == 0
    x_2d = x.reshape(m, k)
    z_2d = z.reshape(m, k)
    x_q, s_wide = pl.pallas_call(
        functools.partial(
            _rmsnorm_gated_fp8_kernel,
            num_heads=h,
            head_dim=d,
            eps=eps,
            use_sigmoid=use_sigmoid,
            quant_dtype=quant_dtype,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, FP8_SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((d,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, FP8_SCALE_LANES), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=fp8_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_rmsnorm_gated_fp8",
    )(x_2d, z_2d, gamma)
    return x_q, s_wide[:, :1]


def _attn_gate_f32(attn_out: jax.Array, gate: jax.Array) -> jax.Array:
    gate_s = jax.nn.sigmoid(gate.astype(jnp.float32))
    return attn_out.astype(jnp.float32) * gate_s


def _attn_gate_fp8_kernel(
    attn_ref,
    gate_ref,
    q_ref,
    s_ref,
    *,
    quant_dtype: jax.typing.DTypeLike,
) -> None:
    y_f32 = _attn_gate_f32(attn_ref[...], gate_ref[...])
    q, s_wide = _quant_row_fp8(y_f32, quant_dtype)
    q_ref[...] = q
    s_ref[...] = s_wide


def _xla_attn_gate_fp8_quant(
    attn_out: jax.Array,
    gate: jax.Array,
    quant_dtype: jax.typing.DTypeLike,
) -> tuple[jax.Array, jax.Array]:
    return quantize_tensor(_attn_gate_f32(attn_out, gate), quant_dtype)


def fused_attn_gate_fp8_quant(
    attn_out: jax.Array,
    gate: jax.Array,
    quant_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn,
    min_tokens: int = GATED_FP8_MIN_TOKENS,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse ``attn_out * sigmoid(gate)`` + dynamic per-row FP8 quantization."""
    if (
        attn_out.ndim != 2
        or attn_out.dtype != jnp.bfloat16
        or gate.shape != attn_out.shape
        or gate.dtype != attn_out.dtype
    ):
        raise ValueError(
            "fused_attn_gate_fp8_quant expects matching 2D bf16 attn_out, gate "
            f"[M, K], got attn={attn_out.dtype}{attn_out.shape}, "
            f"gate={gate.dtype}{gate.shape}"
        )
    if vmem_capacity_bytes < 0:
        raise ValueError(f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}")
    if vmem_capacity_bytes == 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)

    m, k = attn_out.shape
    bm = (
        select_block_m(m, k, vmem_capacity_bytes, min_tokens=min_tokens, gamma_bytes=0)
        if m >= min_tokens
        else None
    )
    if bm is None:
        return _xla_attn_gate_fp8_quant(attn_out, gate, quant_dtype)

    assert m % bm == 0 and bm % _FP8_M_ALIGN == 0
    x_q, s_wide = pl.pallas_call(
        functools.partial(_attn_gate_fp8_kernel, quant_dtype=quant_dtype),
        out_shape=[
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, FP8_SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, FP8_SCALE_LANES), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=fp8_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_attn_gate_fp8",
    )(attn_out, gate)
    return x_q, s_wide[:, :1]

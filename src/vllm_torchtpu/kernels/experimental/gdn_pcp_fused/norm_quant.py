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
"""Gated RMSNorm + per-token FP8 quantize of the fused PCP GDN output.

One Pallas kernel (TPU_GDN_NORM_QUANT_FUSED=kernel) that reads the GDN output
and z once and writes out_proj's FP8 input and its row scales, in place of the
XLA norm fusion and the two FP8 quantize fusions TPU_GDN_NORM_QUANT_FUSED=layout
runs (the XLA path writes the BF16 norm output and reads it twice).

Inputs per local token row (all value heads, PCP splits tokens), token-major
``[tokens, heads * head_dim]`` BF16:
- ``x``: the GDN output after the standalone relayout of the fused kernel's
  per-token tiles (pcp_wrapper.py);
- ``z``: the fused kernel's ``_ztm`` output. Rows at or past ``live_rows`` are
  unwritten and read as 0;
- ``weight``: the norm weight ``[head_dim]``.

Math, per row and value head (vLLM's RMSNormGated: norm before the gate, SiLU
gate, group = one head), in the ops and precision XLA compiles torch_tpu's
RMSNormGated into (as ``gated_rms_norm_token_major`` in
layers/core/gdn_attention.py):
``y = bf16(((f32(x) * rsqrt(sum_d(f32(x)^2) * (1/head_dim) + eps)) * f32(w))
* (f32(z) / (1 + exp(-f32(z)))))``. The head_dim sum of squares is one
128-lane reduction per head (Mosaic's lane-reduction order, which may differ
from XLA's). Then the per-row FP8 quantize of
``kernels/quantized_matmul/util.quantize_tensor``: ``scale = max_row(|y|) *
(1/448)`` (XLA's rewrite of the division by the FP8 maximum), 1 where that is
0, and ``fp8(clip(f32(y) / scale, -448, 448))``. On v7 with libtpu 0.0.50
the FP8 bytes and scales equal the XLA path's bit for bit; Mosaic's exp, rsqrt
and division could differ from XLA's by an ulp on another libtpu, and then
single FP8 values would land one FP8 step apart.

Each grid step takes ``block_rows`` token rows: the first loop normalizes two
heads (256 lanes) per step into a BF16 VMEM copy of the rows while keeping the
running |y| maximum, the second quantizes that copy.
"""

import functools
import math

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.quantized_matmul.util import (
    FP8_SCALE_LANES,
    get_max_min,
)

_LANES = 128
# 1-byte FP8 output tiles hold 32 rows (8 sublanes x 4-row packing).
_FP8_ROW_ALIGN = 32
# Per block row: x and z double-buffered (2 x 2 x 2 B), the FP8 output
# double-buffered (2 x 1 B) and the BF16 y scratch (2 B) per channel.
_BYTES_PER_ROW_CHANNEL = 2 * 2 * 2 + 2 * 1 + 2
_BLOCK_ROW_CANDIDATES = (128, 64, 32)
# Head pairs per unrolled loop step. Rolled, one head pair's dependency chain
# (lane reduction, rsqrt, exp) leaves the vector units idle: on v7 at 1024 rows
# per TensorCore the kernel takes 87.5 us rolled, 65 / 62 / 60 us with 2 / 4 /
# 8 pairs per step.
_UNROLL_HEAD_PAIRS = 8
# 90% of VMEM, as the fused GDN kernel and the production GMM kernels use.
_VMEM_LIMIT_FRACTION = 0.9
# Leave room for the FP32 working set of one head pair and Mosaic's spills.
_VMEM_HEADROOM_BYTES = 8 * 1024 * 1024


def select_block_rows(
    num_tokens: int, width: int, vmem_capacity_bytes: int
) -> int | None:
    """Largest block of token rows that divides ``num_tokens`` and fits VMEM."""
    budget = int(vmem_capacity_bytes * _VMEM_LIMIT_FRACTION) - _VMEM_HEADROOM_BYTES
    for rows in _BLOCK_ROW_CANDIDATES:
        if num_tokens % rows:
            continue
        if rows * (width * _BYTES_PER_ROW_CHANNEL + 2 * FP8_SCALE_LANES * 4) <= budget:
            return rows
    return None


def _gated_norm_fp8_kernel(
    live_rows_ref,
    x_ref,
    z_ref,
    w_ref,
    q_ref,
    s_ref,
    y_ref,
    *,
    heads: int,
    head_dim: int,
    eps: float,
    block_rows: int,
    unroll: int,
) -> None:
    f32 = jnp.float32
    pair = 2 * head_dim
    rows = pl.program_id(0) * block_rows + lax.broadcasted_iota(
        jnp.int32, (block_rows, 1), 0
    )
    live = rows < live_rows_ref[0]
    w = w_ref[...].astype(f32)  # [1, head_dim]
    inv_head_dim = 1.0 / head_dim

    def norm_head(x: jax.Array, z: jax.Array) -> jax.Array:
        variance = jnp.sum(x * x, axis=-1, keepdims=True) * inv_head_dim
        out = (x * lax.rsqrt(variance + eps)) * w
        z = jnp.where(live, z, jnp.zeros((), f32))
        out = out * (z / (1.0 + jnp.exp(-z)))
        return out.astype(jnp.bfloat16)

    def norm_pair(p, amax):
        col = pl.ds(pl.multiple_of(p * pair, pair), pair)
        xp = x_ref[:, col].astype(f32)
        x_even, x_odd = xp[:, :head_dim], xp[:, head_dim:]
        zp = z_ref[:, col].astype(f32)
        y_even = norm_head(x_even, zp[:, :head_dim])
        y_odd = norm_head(x_odd, zp[:, head_dim:])
        y_ref[:, col] = jnp.concatenate([y_even, y_odd], axis=1)
        pair_max = jnp.maximum(jnp.abs(y_even), jnp.abs(y_odd))
        return jnp.maximum(amax, pair_max.astype(f32))

    amax = lax.fori_loop(
        0,
        heads // 2,
        norm_pair,
        jnp.zeros((block_rows, head_dim), f32),
        unroll=unroll,
    )
    dtype_max, dtype_min = get_max_min(q_ref.dtype)
    row_max = jnp.max(amax, axis=-1, keepdims=True)
    scale = row_max * (1.0 / dtype_max)
    scale = jnp.where(scale == 0, 1.0, scale)

    def quantize_pair(p, carry):
        col = pl.ds(pl.multiple_of(p * pair, pair), pair)
        y = y_ref[:, col].astype(f32)
        q_ref[:, col] = (y / scale).clip(dtype_min, dtype_max).astype(q_ref.dtype)
        return carry

    lax.fori_loop(0, heads // 2, quantize_pair, 0, unroll=unroll)
    s_ref[...] = jnp.broadcast_to(scale, (block_rows, FP8_SCALE_LANES))


def gated_norm_fp8_quantize(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    live_rows: jax.Array,
    *,
    eps: float,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    vmem_capacity_bytes: int = 0,
    block_rows: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``(x_q [tokens, heads * head_dim], scale [tokens, 1])`` of the gated
    norm of token-major ``x`` and ``z`` (module docstring); ``live_rows`` is an
    int32 ``[1]`` (rows at or past it read z as 0).
    """
    if (
        z.ndim != 2
        or x.shape != z.shape
        or x.dtype != jnp.bfloat16
        or z.dtype != jnp.bfloat16
    ):
        raise ValueError(
            "gated_norm_fp8_quantize takes token-major BF16 x and z of one "
            f"shape, got x {x.dtype} {x.shape}, z {z.dtype} {z.shape}."
        )
    num_tokens, width = z.shape
    head_dim = weight.shape[-1]
    if weight.ndim != 1 or head_dim % _LANES or width % (2 * head_dim):
        raise ValueError(
            "gated_norm_fp8_quantize needs a [head_dim] weight with head_dim a "
            f"multiple of {_LANES} and an even number of heads, got weight "
            f"{weight.shape} for width {width}."
        )
    heads = width // head_dim
    if vmem_capacity_bytes <= 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    if block_rows is None:
        block_rows = select_block_rows(num_tokens, width, vmem_capacity_bytes)
    if block_rows is None or num_tokens % block_rows or block_rows % _FP8_ROW_ALIGN:
        raise ValueError(
            f"gated_norm_fp8_quantize: no {_FP8_ROW_ALIGN}-row-aligned block of "
            f"rows divides {num_tokens} tokens within VMEM (width {width})."
        )
    row_spec = pl.BlockSpec((block_rows, width), lambda i, _: (i, 0))
    kernel_name = f"gdn_pcp_gated_norm_fp8_h{heads}_d{head_dim}_b{block_rows}"
    x_q, scale = pl.pallas_call(
        functools.partial(
            _gated_norm_fp8_kernel,
            heads=heads,
            head_dim=head_dim,
            eps=eps,
            block_rows=block_rows,
            unroll=math.gcd(_UNROLL_HEAD_PAIRS, heads // 2),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, width), quant_dtype),
            jax.ShapeDtypeStruct((num_tokens, FP8_SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tokens // block_rows,),
            in_specs=[
                row_spec,
                row_spec,
                pl.BlockSpec((1, head_dim), lambda i, _: (0, 0)),
            ],
            out_specs=[
                row_spec,
                pl.BlockSpec((block_rows, FP8_SCALE_LANES), lambda i, _: (i, 0)),
            ],
            scratch_shapes=[pltpu.VMEM((block_rows, width), jnp.bfloat16)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(vmem_capacity_bytes * _VMEM_LIMIT_FRACTION),
        ),
        name=kernel_name,
    )(live_rows.astype(jnp.int32).reshape(1), x, z, weight.reshape(1, head_dim))
    return x_q, scale[:, :1]


def gated_norm_fp8_quantize_reference(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    live_rows: jax.Array,
    *,
    eps: float,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
) -> tuple[jax.Array, jax.Array]:
    """The same result from the XLA ops TPU_GDN_NORM_QUANT_FUSED=layout runs:
    the token-major gated norm, then ``quantize_tensor``."""
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    num_tokens, width = z.shape
    head_dim = weight.shape[-1]
    heads = width // head_dim
    x3 = x.reshape(num_tokens, heads, head_dim).astype(jnp.float32)
    z3 = z.reshape(num_tokens, heads, head_dim)
    live = jnp.arange(num_tokens, dtype=jnp.int32) < live_rows.reshape(())
    z3 = jnp.where(live[:, None, None], z3, jnp.zeros((), z3.dtype)).astype(jnp.float32)
    variance = jnp.sum(x3 * x3, axis=-1, keepdims=True) * (1.0 / head_dim)
    out = (x3 * lax.rsqrt(variance + eps)) * weight.astype(jnp.float32)
    out = out * (z3 / (1.0 + jnp.exp(-z3)))
    y = out.astype(jnp.bfloat16).reshape(num_tokens, width)
    return quantize_tensor(y, quant_dtype)

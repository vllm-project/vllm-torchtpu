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
"""Pallas kernel fusing pre-MLP RMSNorm with dynamic per-row FP8 quantization.

Data contract:
- Input ``x`` has shape ``[M, K]`` in ``bfloat16`` with ``K >= 128`` and
  ``K % 128 == 0`` on the fused Pallas path (smaller/unaligned ``K`` or buckets
  rejected by ``should_use_pallas_rmsnorm_fp8`` fall back to
  ``_xla_rmsnorm_fp8_matmul``); ``gamma`` has shape ``[K]`` in ``bfloat16`` or
  ``float32``.
- Inside VMEM, the kernel evaluates RMSNorm in ``float32``, rounds to
  ``bfloat16`` after multiplying by ``gamma + gamma_offset`` (reproducing
  ``ir_ops.rms_norm`` rounding boundaries), quantizes each row via
  ``quantize_block``, and writes ``[M, K]`` 1-byte FP8 activations plus
  ``[M, 128]`` lane-broadcast ``float32`` scales. ``_fused_rmsnorm_fp8_quant``
  slices the scales and returns them as ``[M, 1]``.

Note: Do not add ``from __future__ import annotations`` in this module so
downstream custom-op wrappers can inspect live parameter annotations for static
arguments (``eps``, ``gamma_offset``, ``w8a16_max_rows``,
``vmem_capacity_bytes``).
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_block,
    xla_quantized_matmul,
)

# Minimum padded token count admitted to the Pallas path.
FP8_RMSNORM_MIN_TOKENS = 512
_LANE_ALIGN = 128
_FP8_M_ALIGN = 32  # 8 sublanes * 4-way 1-byte FP8 sublane packing
_SCALE_LANES = 128
# Cap scoped Pallas VMEM at 7/8 of chip capacity (56 MiB on 64 MiB TPU_7X).
_VMEM_LIMIT_NUMERATOR = 7
_VMEM_LIMIT_DENOMINATOR = 8
# Multi-tile footprint per (bm, k) element: 6 bytes for double-buffered I/O
# (2 * (2B bf16 in + 1B fp8 out)) + 8 bytes for two float32 (bm, k) temporaries
# + 2 bytes spill headroom = 16 bytes/elem.
# Single-tile (grid == 1) uses 3 bytes I/O + 8 bytes float32 temporaries +
# 2 bytes spill headroom = 13 bytes/elem.
_MULTI_TILE_BYTES_PER_ELEM = 16
_SINGLE_TILE_BYTES_PER_ELEM = 13
# Narrow output shards (N < 6144) above 8192 rows stay on the XLA fallback.
_NARROW_N_PREFILL_MAX_N = 6144
_NARROW_N_PREFILL_MAX_M = 8192


def _vmem_limit_bytes(vmem_capacity_bytes: int) -> int:
    """Scoped VMEM byte budget passed to ``pltpu.CompilerParams``."""
    return (vmem_capacity_bytes * _VMEM_LIMIT_NUMERATOR) // _VMEM_LIMIT_DENOMINATOR


def _validate_fp8_dtype(dtype: jnp.dtype) -> None:
    resolved = jnp.dtype(dtype)
    if not (jnp.issubdtype(resolved, jnp.floating) and resolved.itemsize == 1):
        raise ValueError(
            "fused_rmsnorm_fp8_matmul requires a 1-byte floating FP8 dtype, "
            f"got {resolved}"
        )


def _validate_x_and_gamma(x: jax.Array, gamma: jax.Array) -> tuple[int, int]:
    if x.ndim != 2 or x.dtype != jnp.bfloat16:
        raise ValueError(
            "fused_rmsnorm_fp8_matmul requires 2D bfloat16 input x [M, K], "
            f"got shape={x.shape}, dtype={x.dtype}"
        )
    m, k = x.shape
    if m <= 0 or k <= 0:
        raise ValueError(
            "fused_rmsnorm_fp8_matmul requires positive dimensions on x, "
            f"got shape={x.shape}"
        )
    if gamma.shape != (k,) or gamma.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(
            "fused_rmsnorm_fp8_matmul requires 1D bfloat16/float32 gamma of "
            f"shape ({k},), got shape={gamma.shape}, dtype={gamma.dtype}"
        )
    return m, k


def _rmsnorm(
    x: jax.Array, gamma: jax.Array, eps: float, gamma_offset: float
) -> jax.Array:
    """RMSNorm matching ``ir_ops.rms_norm``, shared by the kernel and XLA paths.

    Evaluates in ``float32``, multiplies by ``gamma + gamma_offset`` in
    ``float32``, and rounds to ``x.dtype`` exactly once.
    """
    x_f32 = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    rsqrt_var = jax.lax.rsqrt(var + eps)
    gamma_f32 = gamma.astype(jnp.float32)
    if gamma_offset != 0.0:
        gamma_f32 = gamma_f32 + gamma_offset
    return (x_f32 * rsqrt_var * gamma_f32).astype(x.dtype)


def _rmsnorm_fp8_kernel(
    x_ref,
    gamma_ref,
    q_ref,
    s_ref,
    *,
    eps: float,
    gamma_offset: float,
    quant_dtype: jnp.dtype,
) -> None:
    x_norm_bf16 = _rmsnorm(x_ref[...], gamma_ref[...], eps, gamma_offset)
    # Upcast to float32 for Pallas cross-lane max reduction (exact for bf16).
    q, scale = quantize_block(
        x_norm_bf16.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    q_ref[...] = q
    # Write [bm, 128] lane-broadcast f32 to avoid lane-sparse VMEM stores;
    # _fused_rmsnorm_fp8_quant slices back to [:, :1] outside the kernel.
    s_ref[...] = jnp.broadcast_to(scale, (x_norm_bf16.shape[0], _SCALE_LANES))


def _tile_vmem_bytes(
    m: int,
    bm: int,
    k: int,
    *,
    multi_tile_bpe: int = _MULTI_TILE_BYTES_PER_ELEM,
    single_tile_bpe: int = _SINGLE_TILE_BYTES_PER_ELEM,
    gamma_bytes: int | None = None,
) -> int:
    bytes_per_elem = multi_tile_bpe if m > bm else single_tile_bpe
    scale_buffers = 2 if m > bm else 1
    extra_bytes = 4 * k if gamma_bytes is None else gamma_bytes
    return bm * (bytes_per_elem * k + scale_buffers * _SCALE_LANES * 4) + extra_bytes


def select_block_m(
    m: int,
    k: int,
    vmem_capacity_bytes: int,
    *,
    multi_tile_bpe: int = _MULTI_TILE_BYTES_PER_ELEM,
    single_tile_bpe: int = _SINGLE_TILE_BYTES_PER_ELEM,
    max_bm: int | None = None,
    gamma_bytes: int | None = None,
) -> int | None:
    """Pick the largest valid ``block_m`` fitting the scoped VMEM budget.

    Requires ``k >= 128`` and ``k % 128 == 0`` for full-lane ``(bm, k)`` TPU
    DMAs, and ``bm % 32 == 0`` for 1-byte FP8 sublane packing (``8 * 4 = 32``).
    """
    if m <= 0 or k < _LANE_ALIGN or k % _LANE_ALIGN != 0 or vmem_capacity_bytes <= 0:
        return None
    cap = m if max_bm is None else max_bm
    limit = _vmem_limit_bytes(vmem_capacity_bytes)
    for candidate in (512, 256, 128, 64, 32):
        if (
            candidate <= cap
            and m >= candidate
            and m % candidate == 0
            and _tile_vmem_bytes(
                m,
                candidate,
                k,
                multi_tile_bpe=multi_tile_bpe,
                single_tile_bpe=single_tile_bpe,
                gamma_bytes=gamma_bytes,
            )
            <= limit
        ):
            return candidate
    return None


def _select_pallas_block_m(
    m: int,
    k: int,
    n: int,
    vmem_capacity_bytes: int,
    *,
    w8a16_max_rows: int,
) -> int | None:
    """``block_m`` when padded bucket ``(m, k, n)`` lowers via Pallas, else None."""
    if m < FP8_RMSNORM_MIN_TOKENS or m <= w8a16_max_rows or n <= 0:
        return None
    if n < _NARROW_N_PREFILL_MAX_N and m > _NARROW_N_PREFILL_MAX_M:
        return None
    return select_block_m(m, k, vmem_capacity_bytes)


def should_use_pallas_rmsnorm_fp8(
    m: int,
    k: int,
    n: int,
    vmem_capacity_bytes: int,
    *,
    w8a16_max_rows: int = 0,
) -> bool:
    """True when padded ``compile_sizes`` bucket ``(m, k, n)`` lowers via Pallas.

    Keeping token-count gating inside JAX lowering (where ``m`` compares against
    the concrete padded ``compile_sizes`` bucket) avoids installing ``SymInt``
    guards in TorchDynamo that would split buckets across multiple FX traces.
    """
    bm = _select_pallas_block_m(
        m, k, n, vmem_capacity_bytes, w8a16_max_rows=w8a16_max_rows
    )
    return bm is not None


def _fused_rmsnorm_fp8_quant(
    x: jax.Array,
    gamma: jax.Array,
    quant_dtype: jnp.dtype,
    eps: float,
    gamma_offset: float,
    *,
    bm: int,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array]:
    """Run fused RMSNorm + dynamic per-row FP8 quantization -> ``(x_q, x_s)``.

    ``fused_rmsnorm_fp8_matmul`` validates the operands, and ``bm`` must come
    from ``select_block_m`` for the same ``(m, k, vmem_capacity_bytes)``.
    """
    m, k = x.shape
    # Bounds checks are off and the grid is (m // bm,), so a misaligned tile
    # would silently leave the tail rows unwritten.
    assert m % bm == 0 and bm % _FP8_M_ALIGN == 0, f"invalid tile: m={m}, bm={bm}"
    x_q, s_wide = pl.pallas_call(
        functools.partial(
            _rmsnorm_fp8_kernel,
            eps=eps,
            gamma_offset=gamma_offset,
            quant_dtype=quant_dtype,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, _SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((k,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, _SCALE_LANES), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_rmsnorm_fp8",
    )(x, gamma)
    return x_q, s_wide[:, :1]


def _xla_rmsnorm_fp8_matmul(
    x: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float,
    gamma_offset: float,
    *,
    quantize_activation: bool = True,
) -> jax.Array:
    """Native XLA fallback matching ``ir_ops.rms_norm`` + ``xla_quantized_matmul``."""
    normed = _rmsnorm(x, gamma, eps, gamma_offset)
    return xla_quantized_matmul(
        normed, w_q, w_s, quantize_activation=quantize_activation
    )


def fused_rmsnorm_fp8_matmul(
    x: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = 1e-6,
    gamma_offset: float = 0.0,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> jax.Array:
    """Fuse RMSNorm + dynamic per-row FP8 quantization ahead of ``dot_general``.

    Passing ``vmem_capacity_bytes=0`` queries ``pltpu.get_tpu_info()``; negative
    values raise ``ValueError``.
    """
    m, k = _validate_x_and_gamma(x, gamma)
    if w_q.ndim != 2 or w_q.shape[0] != k or w_q.shape[1] <= 0:
        raise ValueError(f"Expected 2D w_q with shape ({k}, N>0), got {w_q.shape}")
    _validate_fp8_dtype(w_q.dtype)
    n = w_q.shape[1]
    if (
        w_s.ndim != 1
        or w_s.shape[0] not in (1, n)
        or not jnp.issubdtype(w_s.dtype, jnp.floating)
    ):
        raise ValueError(
            f"Expected 1D floating per-channel ({n},) or per-tensor (1,) w_s, "
            f"got w_s.shape={w_s.shape}, dtype={w_s.dtype} for w_q.shape={w_q.shape}"
        )
    if vmem_capacity_bytes < 0:
        raise ValueError(f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}")
    if vmem_capacity_bytes == 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)

    bm = _select_pallas_block_m(
        m, k, n, vmem_capacity_bytes, w8a16_max_rows=w8a16_max_rows
    )
    if bm is None:
        use_w8a16 = m <= w8a16_max_rows
        return _xla_rmsnorm_fp8_matmul(
            x, gamma, w_q, w_s, eps, gamma_offset, quantize_activation=not use_w8a16
        )

    x_q, x_s = _fused_rmsnorm_fp8_quant(
        x,
        gamma,
        w_q.dtype,
        eps,
        gamma_offset,
        bm=bm,
        vmem_capacity_bytes=vmem_capacity_bytes,
    )
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out = out * x_s * jnp.expand_dims(w_s, 0)
    return out.astype(x.dtype)

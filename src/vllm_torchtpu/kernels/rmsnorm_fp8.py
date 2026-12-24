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
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

# Minimum padded token count admitted to the standalone matmul Pallas path.
FP8_RMSNORM_MIN_TOKENS = 512
# Minimum padded token count admitted to fused add-norm / norm-quant Pallas paths.
FP8_FUSED_QUANT_MIN_TOKENS = 128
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


def _tile_vmem_bytes(m: int, bm: int, k: int) -> int:
    bytes_per_elem = (
        _MULTI_TILE_BYTES_PER_ELEM if m > bm else _SINGLE_TILE_BYTES_PER_ELEM
    )
    scale_buffers = 2 if m > bm else 1
    return bm * (bytes_per_elem * k + scale_buffers * _SCALE_LANES * 4) + 4 * k


def select_block_m(
    m: int,
    k: int,
    vmem_capacity_bytes: int,
) -> int | None:
    """Pick the largest valid ``block_m`` fitting the scoped VMEM budget.

    Requires ``k >= 128`` and ``k % 128 == 0`` for full-lane ``(bm, k)`` TPU
    DMAs, and ``bm % 32 == 0`` for 1-byte FP8 sublane packing (``8 * 4 = 32``).
    """
    if m <= 0 or k < _LANE_ALIGN or k % _LANE_ALIGN != 0 or vmem_capacity_bytes <= 0:
        return None
    limit = _vmem_limit_bytes(vmem_capacity_bytes)
    for candidate in (512, 256, 128, 64, 32):
        if (
            m >= candidate
            and m % candidate == 0
            and _tile_vmem_bytes(m, candidate, k) <= limit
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


def _resolve_vmem_capacity_bytes(vmem_capacity_bytes: int) -> int:
    """Resolve TPU VMEM budget, returning 0 on non-TPU backends so CPU tests use XLA."""
    if vmem_capacity_bytes < 0:
        raise ValueError(f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}")
    if vmem_capacity_bytes > 0:
        return vmem_capacity_bytes
    if jax.default_backend() != "tpu":
        return 0
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def _select_fused_block_m(
    m: int,
    k: int,
    vmem_capacity_bytes: int,
    *,
    extra_bytes_per_elem: int = 0,
    min_tokens: int = FP8_FUSED_QUANT_MIN_TOKENS,
) -> int | None:
    """Pick the largest valid ``block_m`` for fused VMEM quant kernels."""
    if (
        m < min_tokens
        or k < _LANE_ALIGN
        or k % _LANE_ALIGN != 0
        or vmem_capacity_bytes <= 0
    ):
        return None
    limit = _vmem_limit_bytes(vmem_capacity_bytes)
    for candidate in (512, 256, 128, 64, 32):
        if m >= candidate and m % candidate == 0:
            vmem = _tile_vmem_bytes(m, candidate, k) + (
                candidate * k * extra_bytes_per_elem
            )
            if vmem <= limit:
                return candidate
    return None


def _add_rmsnorm(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    eps: float,
    gamma_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Residual add + RMSNorm matching ``ir_ops.fused_add_rms_norm`` bit-for-bit."""
    new_residual = (x.astype(jnp.float32) + residual.astype(jnp.float32)).astype(
        x.dtype
    )
    normed = _rmsnorm(new_residual, gamma, eps, gamma_offset)
    return normed, new_residual


def _silu_and_mul_bf16(gate: jax.Array, up: jax.Array) -> jax.Array:
    """SiLU-and-mul with the exact bfloat16 rounding of upstream vLLM ``SiluAndMul``."""
    gate_bf16 = gate.astype(jnp.bfloat16)
    up_bf16 = up.astype(jnp.bfloat16)
    silu = jax.nn.silu(gate_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
    return silu * up_bf16


def _add_rmsnorm_fp8_kernel(
    x_ref,
    res_ref,
    gamma_ref,
    q_ref,
    s_ref,
    new_res_ref,
    *,
    eps: float,
    gamma_offset: float,
    quant_dtype: jnp.dtype,
) -> None:
    normed_bf16, new_res = _add_rmsnorm(
        x_ref[...], res_ref[...], gamma_ref[...], eps, gamma_offset
    )
    new_res_ref[...] = new_res
    q, scale = quantize_block(
        normed_bf16.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    q_ref[...] = q
    s_ref[...] = jnp.broadcast_to(scale, (normed_bf16.shape[0], _SCALE_LANES))


def _add_rmsnorm_bf16_fp8_kernel(
    x_ref,
    res_ref,
    gamma_ref,
    normed_ref,
    q_ref,
    s_ref,
    new_res_ref,
    *,
    eps: float,
    gamma_offset: float,
    quant_dtype: jnp.dtype,
) -> None:
    normed_bf16, new_res = _add_rmsnorm(
        x_ref[...], res_ref[...], gamma_ref[...], eps, gamma_offset
    )
    new_res_ref[...] = new_res
    normed_ref[...] = normed_bf16
    q, scale = quantize_block(
        normed_bf16.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    q_ref[...] = q
    s_ref[...] = jnp.broadcast_to(scale, (normed_bf16.shape[0], _SCALE_LANES))


def _silu_mul_fp8_kernel(
    gate_up_ref,
    q_ref,
    s_ref,
    *,
    quant_dtype: jnp.dtype,
) -> None:
    gate_up = gate_up_ref[...]
    half = gate_up.shape[1] // 2
    mid_bf16 = _silu_and_mul_bf16(gate_up[:, :half], gate_up[:, half:])
    q, scale = quantize_block(
        mid_bf16.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    q_ref[...] = q
    s_ref[...] = jnp.broadcast_to(scale, (mid_bf16.shape[0], _SCALE_LANES))


def _fused_add_rmsnorm_fp8_quant(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    quant_dtype: jnp.dtype,
    eps: float,
    gamma_offset: float = 0.0,
    *,
    bm: int,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused Add + RMSNorm + per-row FP8 quant -> ``(x_q, x_s, new_res)``."""
    m, k = x.shape
    assert m % bm == 0 and bm % _FP8_M_ALIGN == 0, f"invalid tile: m={m}, bm={bm}"
    x_q, s_wide, new_res = pl.pallas_call(
        functools.partial(
            _add_rmsnorm_fp8_kernel,
            eps=eps,
            gamma_offset=gamma_offset,
            quant_dtype=quant_dtype,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, _SCALE_LANES), jnp.float32),
            jax.ShapeDtypeStruct((m, k), x.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((k,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, _SCALE_LANES), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_add_rmsnorm_fp8",
    )(x, residual, gamma)
    return x_q, s_wide[:, :1], new_res


def _fused_add_rmsnorm_bf16_and_fp8_quant_pallas(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    quant_dtype: jnp.dtype,
    eps: float,
    gamma_offset: float = 0.0,
    *,
    bm: int,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused Add + RMSNorm -> ``(normed_bf16, x_q, x_s, new_res)`` in VMEM."""
    m, k = x.shape
    assert m % bm == 0 and bm % _FP8_M_ALIGN == 0, f"invalid tile: m={m}, bm={bm}"
    normed, x_q, s_wide, new_res = pl.pallas_call(
        functools.partial(
            _add_rmsnorm_bf16_fp8_kernel,
            eps=eps,
            gamma_offset=gamma_offset,
            quant_dtype=quant_dtype,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((m, k), x.dtype),
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, _SCALE_LANES), jnp.float32),
            jax.ShapeDtypeStruct((m, k), x.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((k,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, _SCALE_LANES), lambda i: (i, 0)),
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_add_rmsnorm_bf16_fp8",
    )(x, residual, gamma)
    return normed, x_q, s_wide[:, :1], new_res


def _fused_silu_mul_fp8_quant(
    gate_up: jax.Array,
    quant_dtype: jnp.dtype,
    *,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array]:
    """Fuse ``SiluAndMul`` + FP8 quant on ``[M, 2*I]`` -> ``([M, I], [M, 1])``."""
    m, two_inter = gate_up.shape
    inter = two_inter // 2
    bm = _select_fused_block_m(
        m,
        inter,
        vmem_capacity_bytes,
        extra_bytes_per_elem=6,  # gate_up is 2x width in bf16
    )
    if bm is None:
        gate, up = jnp.split(gate_up, 2, axis=-1)
        mid = _silu_and_mul_bf16(gate, up)
        mid_q, mid_s = quantize_block(mid, axis=-1, target_dtype=quant_dtype)
        return mid_q, mid_s.astype(jnp.float32)

    mid_q, s_wide = pl.pallas_call(
        functools.partial(_silu_mul_fp8_kernel, quant_dtype=quant_dtype),
        out_shape=[
            jax.ShapeDtypeStruct((m, inter), quant_dtype),
            jax.ShapeDtypeStruct((m, _SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=[pl.BlockSpec((bm, two_inter), lambda i: (i, 0))],
            out_specs=[
                pl.BlockSpec((bm, inter), lambda i: (i, 0)),
                pl.BlockSpec((bm, _SCALE_LANES), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_silu_mul_fp8",
    )(gate_up)
    return mid_q, s_wide[:, :1]


def fused_rmsnorm_fp8_linear(
    x: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> jax.Array:
    """Fuse RMSNorm + FP8 quant (or W8A16 for small M) + per-channel linear."""
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed = _rmsnorm(x, gamma, eps, 0.0)
        return xla_quantized_matmul(normed, w_q, w_s, quantize_activation=False)
    bm = _select_fused_block_m(m, k, vmem)
    if bm is not None:
        x_q, x_s = _fused_rmsnorm_fp8_quant(
            x, gamma, w_q.dtype, eps, 0.0, bm=bm, vmem_capacity_bytes=vmem
        )
        return xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=x.dtype)
    normed = _rmsnorm(x, gamma, eps, 0.0)
    return xla_quantized_matmul(normed, w_q, w_s, quantize_activation=True)


def fused_rmsnorm_fp8_dual_linear(
    x: jax.Array,
    gamma: jax.Array,
    w1_q: jax.Array,
    w1_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse RMSNorm + single FP8 quant shared across two per-channel FP8 linears."""
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed = _rmsnorm(x, gamma, eps, 0.0)
        return (
            xla_quantized_matmul(normed, w1_q, w1_s, quantize_activation=False),
            xla_quantized_matmul(normed, w2_q, w2_s, quantize_activation=False),
        )
    bm = _select_fused_block_m(m, k, vmem)
    if bm is not None:
        x_q, x_s = _fused_rmsnorm_fp8_quant(
            x, gamma, w1_q.dtype, eps, 0.0, bm=bm, vmem_capacity_bytes=vmem
        )
    else:
        normed = _rmsnorm(x, gamma, eps, 0.0)
        x_q, x_s = quantize_block(normed, axis=-1, target_dtype=w1_q.dtype)
        x_s = x_s.astype(jnp.float32)
    return (
        xla_prequantized_matmul(x_q, x_s, w1_q, w1_s, out_dtype=x.dtype),
        xla_prequantized_matmul(x_q, x_s, w2_q, w2_s, out_dtype=x.dtype),
    )


def fused_add_rmsnorm_fp8_linear(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse Add + RMSNorm + FP8 quant + per-channel linear -> ``(out, new_res)``."""
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        out = xla_quantized_matmul(normed, w_q, w_s, quantize_activation=False)
        return out, new_res
    bm = _select_fused_block_m(m, k, vmem, extra_bytes_per_elem=8)
    if bm is not None:
        x_q, x_s, new_res = _fused_add_rmsnorm_fp8_quant(
            x, residual, gamma, w_q.dtype, eps, 0.0, bm=bm, vmem_capacity_bytes=vmem
        )
        out = xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=x.dtype)
        return out, new_res
    normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
    out = xla_quantized_matmul(normed, w_q, w_s, quantize_activation=True)
    return out, new_res


def fused_add_rmsnorm_fp8_dual_linear(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w1_q: jax.Array,
    w1_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fuse Add + RMSNorm + shared FP8 quant across two linears."""
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        return (
            xla_quantized_matmul(normed, w1_q, w1_s, quantize_activation=False),
            xla_quantized_matmul(normed, w2_q, w2_s, quantize_activation=False),
            new_res,
        )
    bm = _select_fused_block_m(m, k, vmem, extra_bytes_per_elem=8)
    if bm is not None:
        x_q, x_s, new_res = _fused_add_rmsnorm_fp8_quant(
            x, residual, gamma, w1_q.dtype, eps, 0.0, bm=bm, vmem_capacity_bytes=vmem
        )
    else:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        x_q, x_s = quantize_block(normed, axis=-1, target_dtype=w1_q.dtype)
        x_s = x_s.astype(jnp.float32)
    return (
        xla_prequantized_matmul(x_q, x_s, w1_q, w1_s, out_dtype=x.dtype),
        xla_prequantized_matmul(x_q, x_s, w2_q, w2_s, out_dtype=x.dtype),
        new_res,
    )


def _rmsnorm_bf16_and_fp8_kernel(
    x_ref,
    gamma_ref,
    normed_ref,
    q_ref,
    s_ref,
    *,
    eps: float,
    gamma_offset: float,
    quant_dtype: jnp.dtype,
) -> None:
    normed = _rmsnorm(x_ref[...], gamma_ref[...], eps, gamma_offset)
    normed_ref[...] = normed
    q, scale = quantize_block(
        normed.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    q_ref[...] = q
    s_ref[...] = jnp.broadcast_to(scale, (normed.shape[0], _SCALE_LANES))


def _fused_rmsnorm_bf16_and_fp8_quant_pallas(
    x: jax.Array,
    gamma: jax.Array,
    quant_dtype: jnp.dtype,
    eps: float,
    gamma_offset: float,
    *,
    bm: int,
    vmem_capacity_bytes: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    m, k = x.shape
    vmem_limit = _vmem_limit_bytes(vmem_capacity_bytes)
    kernel = functools.partial(
        _rmsnorm_bf16_and_fp8_kernel,
        eps=eps,
        gamma_offset=gamma_offset,
        quant_dtype=quant_dtype,
    )
    normed, x_q, x_s_padded = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, k), x.dtype),
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, _SCALE_LANES), jnp.float32),
        ),
        grid=(m // bm,),
        in_specs=(
            pl.BlockSpec((bm, k), lambda i: (i, 0)),
            pl.BlockSpec((k,), lambda _: (0,)),
        ),
        out_specs=(
            pl.BlockSpec((bm, k), lambda i: (i, 0)),
            pl.BlockSpec((bm, k), lambda i: (i, 0)),
            pl.BlockSpec((bm, _SCALE_LANES), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
        name="fused_rmsnorm_bf16_fp8",
    )(x, gamma)
    return normed, x_q, x_s_padded[:, :1]


def fused_rmsnorm_bf16_and_fp8_quant(
    x: jax.Array,
    gamma: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fuse RMSNorm -> ``(normed_bf16, x_q_u8, x_s)`` in one pass.

    Used on layer 0 when a BF16 consumer (e.g. ``indexer.wk_weights_proj``) and
    an FP8 consumer (``fused_qkv_a_proj``) share the same RMSNorm input.
    """
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed = _rmsnorm(x, gamma, eps, 0.0)
        dummy_q = jnp.zeros((m, k), dtype=jnp.uint8)
        dummy_s = jnp.ones((m, 1), dtype=jnp.float32)
        return normed, dummy_q, dummy_s
    bm = _select_fused_block_m(m, k, vmem, extra_bytes_per_elem=6)
    if bm is not None:
        normed, x_q, x_s = _fused_rmsnorm_bf16_and_fp8_quant_pallas(
            x,
            gamma,
            jnp.float8_e4m3fn,
            eps,
            0.0,
            bm=bm,
            vmem_capacity_bytes=vmem,
        )
    else:
        normed = _rmsnorm(x, gamma, eps, 0.0)
        x_q, x_s = quantize_block(normed, axis=-1, target_dtype=jnp.float8_e4m3fn)
        x_s = x_s.astype(jnp.float32)
    return normed, jax.lax.bitcast_convert_type(x_q, jnp.uint8), x_s


def prequantized_or_w8a16_fp8_matmul(
    x_bf16: jax.Array,
    x_q_u8: jax.Array,
    x_s: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """W8A16 matmul when ``0 < m <= w8a16_max_rows``, else pre-quantized W8A8."""
    if 0 < x_bf16.shape[0] <= w8a16_max_rows:
        return xla_quantized_matmul(x_bf16, w_q, w_s, quantize_activation=False)
    x_q = jax.lax.bitcast_convert_type(x_q_u8, w_q.dtype)
    return xla_prequantized_matmul(x_q, x_s, w_q, w_s, out_dtype=x_bf16.dtype)


def fused_add_rmsnorm_bf16_and_fp8_quant(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fuse Add + RMSNorm -> ``(normed_bf16, x_q_u8, x_s, new_res)`` in one pass.

    Used before MoE blocks where router/routed experts read ``normed_bf16`` and
    shared experts consume ``(x_q_u8, x_s)`` without re-reading ``normed_bf16``.
    When ``m <= w8a16_max_rows``, returns zero-cost placeholder ``(x_q_u8, x_s)``
    that XLA dead-code-eliminates because downstream shared MLP uses ``normed_bf16``.
    """
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    if 0 < m <= w8a16_max_rows:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        dummy_q = jnp.zeros((m, k), dtype=jnp.uint8)
        dummy_s = jnp.ones((m, 1), dtype=jnp.float32)
        return normed, dummy_q, dummy_s, new_res
    bm = _select_fused_block_m(m, k, vmem, extra_bytes_per_elem=12)
    if bm is not None:
        normed, x_q, x_s, new_res = _fused_add_rmsnorm_bf16_and_fp8_quant_pallas(
            x,
            residual,
            gamma,
            jnp.float8_e4m3fn,
            eps,
            0.0,
            bm=bm,
            vmem_capacity_bytes=vmem,
        )
    else:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        x_q, x_s = quantize_block(normed, axis=-1, target_dtype=jnp.float8_e4m3fn)
        x_s = x_s.astype(jnp.float32)
    return normed, jax.lax.bitcast_convert_type(x_q, jnp.uint8), x_s, new_res


def _fused_gated_mlp_from_gate_up(
    gate_up: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    *,
    use_w8a16: bool,
    vmem_capacity_bytes: int,
) -> jax.Array:
    if use_w8a16:
        gate, up = jnp.split(gate_up, 2, axis=-1)
        mid = _silu_and_mul_bf16(gate, up)
        return xla_quantized_matmul(mid, w2_q, w2_s, quantize_activation=False)
    mid_q, mid_s = _fused_silu_mul_fp8_quant(
        gate_up, w2_q.dtype, vmem_capacity_bytes=vmem_capacity_bytes
    )
    return xla_prequantized_matmul(mid_q, mid_s, w2_q, w2_s, out_dtype=gate_up.dtype)


def fused_fp8_gated_mlp(
    x: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> jax.Array:
    """Fuse FP8 ``gate_up_proj`` + ``SiluAndMul`` + FP8 quant + ``down_proj``."""
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    use_w8a16 = 0 < x.shape[0] <= w8a16_max_rows
    gate_up = xla_quantized_matmul(x, w13_q, w13_s, quantize_activation=not use_w8a16)
    return _fused_gated_mlp_from_gate_up(
        gate_up, w2_q, w2_s, use_w8a16=use_w8a16, vmem_capacity_bytes=vmem
    )


def fused_prequantized_fp8_gated_mlp(
    x_bf16: jax.Array,
    x_q_u8: jax.Array,
    x_s: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> jax.Array:
    """Fuse ``gate_up_proj`` + ``SiluAndMul`` + ``down_proj`` with pre-quantized x.

    When ``m <= w8a16_max_rows``, reads ``x_bf16`` in W8A16 so XLA eliminates
    ``(x_q_u8, x_s)``; otherwise consumes ``(x_q_u8, x_s)`` directly.
    """
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    use_w8a16 = 0 < x_bf16.shape[0] <= w8a16_max_rows
    if use_w8a16:
        gate_up = xla_quantized_matmul(x_bf16, w13_q, w13_s, quantize_activation=False)
    else:
        x_q_fp8 = jax.lax.bitcast_convert_type(x_q_u8, jnp.float8_e4m3fn)
        gate_up = xla_prequantized_matmul(
            x_q_fp8, x_s, w13_q, w13_s, out_dtype=x_bf16.dtype
        )
    return _fused_gated_mlp_from_gate_up(
        gate_up, w2_q, w2_s, use_w8a16=use_w8a16, vmem_capacity_bytes=vmem
    )


def fused_add_rmsnorm_fp8_gated_mlp(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse Add + RMSNorm + FP8 ``gate_up_proj`` + ``SiluAndMul`` + ``down_proj``."""
    m, k = _validate_x_and_gamma(x, gamma)
    vmem = _resolve_vmem_capacity_bytes(vmem_capacity_bytes)
    use_w8a16 = 0 < m <= w8a16_max_rows
    if use_w8a16:
        normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
        gate_up = xla_quantized_matmul(normed, w13_q, w13_s, quantize_activation=False)
    else:
        bm = _select_fused_block_m(m, k, vmem, extra_bytes_per_elem=8)
        if bm is not None:
            x_q, x_s, new_res = _fused_add_rmsnorm_fp8_quant(
                x,
                residual,
                gamma,
                w13_q.dtype,
                eps,
                0.0,
                bm=bm,
                vmem_capacity_bytes=vmem,
            )
            gate_up = xla_prequantized_matmul(x_q, x_s, w13_q, w13_s, out_dtype=x.dtype)
        else:
            normed, new_res = _add_rmsnorm(x, residual, gamma, eps, 0.0)
            gate_up = xla_quantized_matmul(
                normed, w13_q, w13_s, quantize_activation=True
            )
    out = _fused_gated_mlp_from_gate_up(
        gate_up, w2_q, w2_s, use_w8a16=use_w8a16, vmem_capacity_bytes=vmem
    )
    return out, new_res

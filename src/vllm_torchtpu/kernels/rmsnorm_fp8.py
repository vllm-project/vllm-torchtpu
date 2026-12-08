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

- ``fused_add_rmsnorm_fp8_quant`` extends this with an optional ``residual``
  input/output (rounded to ``bfloat16`` before normalization to match
  ``ir_ops.fused_add_rms_norm``), an optional ``normed`` ``bfloat16`` output,
  and row padding/slicing for arbitrary ``M``.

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


def _validate_fp8_dtype(
    dtype: jnp.dtype, caller: str = "fused_rmsnorm_fp8_matmul"
) -> None:
    resolved = jnp.dtype(dtype)
    if not (jnp.issubdtype(resolved, jnp.floating) and resolved.itemsize == 1):
        raise ValueError(
            f"{caller} requires a 1-byte floating FP8 dtype, got {resolved}"
        )


def _validate_x_and_gamma(
    x: jax.Array, gamma: jax.Array, caller: str = "fused_rmsnorm_fp8_matmul"
) -> tuple[int, int]:
    if x.ndim != 2 or x.dtype != jnp.bfloat16:
        raise ValueError(
            f"{caller} requires 2D bfloat16 input x [M, K], "
            f"got shape={x.shape}, dtype={x.dtype}"
        )
    m, k = x.shape
    if m <= 0 or k <= 0:
        raise ValueError(
            f"{caller} requires positive dimensions on x, got shape={x.shape}"
        )
    if gamma.shape != (k,) or gamma.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(
            f"{caller} requires 1D bfloat16/float32 gamma of "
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


# ---------------------------------------------------------------------------
# Standalone fused Add + RMSNorm/GemmaRMSNorm + dynamic per-row FP8 quant
# ---------------------------------------------------------------------------

_DEFAULT_STANDALONE_BM = 64
_MIN_SCALE = 1e-12


def _pad_rows(x: jax.Array, bm: int) -> jax.Array:
    """Pads 2D array `[m, k]` along axis 0 to a multiple of `bm`."""
    rem = x.shape[0] % bm
    return x if rem == 0 else jnp.pad(x, ((0, bm - rem), (0, 0)))


def _standalone_tile_bytes(
    m: int, bm: int, k: int, *, has_residual: bool, return_normed: bool
) -> int:
    # Extra bf16 I/O on top of _tile_vmem_bytes: residual in+out (4B) and
    # normed_bf16 out (2B), double-buffered when m > bm.
    extra_io_bytes = (4 if has_residual else 0) + (2 if return_normed else 0)
    io_mult = 2 if m > bm else 1
    return _tile_vmem_bytes(m, bm, k) + io_mult * extra_io_bytes * bm * k


def _select_standalone_bm(
    m: int,
    k: int,
    *,
    has_residual: bool,
    return_normed: bool,
    bm: int | None,
    vmem_capacity_bytes: int,
) -> int:
    """Selects a Pallas row tile `bm` (multiple of 32) fitting VMEM."""
    limit = _vmem_limit_bytes(vmem_capacity_bytes)
    if bm is not None and bm > 0:
        if bm % _FP8_M_ALIGN != 0:
            raise ValueError(
                f"bm must be a multiple of {_FP8_M_ALIGN}, got bm={bm}"
            )
        req = _standalone_tile_bytes(
            m, bm, k, has_residual=has_residual, return_normed=return_normed
        )
        if req > limit:
            raise ValueError(
                f"bm={bm} requires {req} VMEM bytes for k={k}, "
                f"exceeding limit {limit}"
            )
        return bm
    preferred = min(_DEFAULT_STANDALONE_BM, max(_FP8_M_ALIGN, m))
    for candidate in (64, 32):
        if candidate > preferred:
            continue
        tile_bytes = _standalone_tile_bytes(
            m,
            candidate,
            k,
            has_residual=has_residual,
            return_normed=return_normed,
        )
        if tile_bytes <= limit:
            return candidate
    return _FP8_M_ALIGN


def _xla_add_rmsnorm_fp8_quant(
    x: jax.Array,
    gamma: jax.Array,
    residual: jax.Array | None,
    *,
    eps: float,
    gamma_offset: float,
    quant_dtype: jnp.dtype,
    return_normed: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Pure-XLA reference / fallback for `fused_add_rmsnorm_fp8_quant`."""
    res_out = None
    if residual is not None:
        h = (x.astype(jnp.float32) + residual.astype(jnp.float32)).astype(x.dtype)
        res_out = h
    else:
        h = x
    normed = _rmsnorm(h, gamma, eps, gamma_offset)
    x_q, x_scale = quantize_block(
        normed.astype(jnp.float32), axis=1, target_dtype=quant_dtype
    )
    return x_q, x_scale, res_out, (normed if return_normed else None)


def fused_add_rmsnorm_fp8_quant(
    x: jax.Array,
    gamma: jax.Array,
    residual: jax.Array | None = None,
    *,
    eps: float = 1e-6,
    gamma_offset: float = 0.0,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    return_normed: bool = True,
    bm: int | None = None,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Fuses optional residual add + RMSNorm/GemmaRMSNorm + FP8 row-quant.

    Returns ``(x_q, x_scale, res_out, normed)``; falls back to pure XLA off TPU
    or when ``K < 128`` or ``K % 128 != 0``.
    """
    caller = "fused_add_rmsnorm_fp8_quant"
    m_orig, k = _validate_x_and_gamma(x, gamma, caller=caller)
    _validate_fp8_dtype(quant_dtype, caller=caller)
    if residual is not None and residual.shape != x.shape:
        raise ValueError(f"residual shape {residual.shape} != x shape {x.shape}")
    if vmem_capacity_bytes < 0:
        raise ValueError(
            f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}"
        )

    if jax.default_backend() != "tpu" or k < _LANE_ALIGN or k % _LANE_ALIGN != 0:
        return _xla_add_rmsnorm_fp8_quant(
            x, gamma, residual, eps=eps, gamma_offset=gamma_offset,
            quant_dtype=quant_dtype, return_normed=return_normed,
        )

    if vmem_capacity_bytes == 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)

    tile_bm = _select_standalone_bm(
        m_orig, k, has_residual=residual is not None,
        return_normed=return_normed, bm=bm,
        vmem_capacity_bytes=vmem_capacity_bytes,
    )
    x_pad = _pad_rows(x, tile_bm)
    m_pad = x_pad.shape[0]
    w_f32 = gamma.astype(jnp.float32)
    if gamma_offset != 0.0:
        w_f32 = w_f32 + gamma_offset
    w_2d = jnp.broadcast_to(w_f32[None, :], (16, k))
    inv_k = 1.0 / float(k)
    fp8_max = float(jnp.finfo(quant_dtype).max)
    inv_fp8_max = 1.0 / fp8_max
    out_dtype = x.dtype
    has_res = residual is not None

    def _kernel(*refs):
        x_ref, w_ref = refs[0], refs[1]
        idx = 2
        res_ref = refs[idx] if has_res else None
        idx += int(has_res)
        xq_ref, xs_ref = refs[idx], refs[idx + 1]
        idx += 2
        res_out_ref = refs[idx] if has_res else None
        idx += int(has_res)
        normed_ref = refs[idx] if return_normed else None

        h_f32 = x_ref[...].astype(jnp.float32)
        if res_ref is not None and res_out_ref is not None:
            res_bf16 = (h_f32 + res_ref[...].astype(jnp.float32)).astype(
                out_dtype
            )
            res_out_ref[...] = res_bf16
            h_f32 = res_bf16.astype(jnp.float32)

        mean_sq = jnp.sum(h_f32 * h_f32, axis=-1, keepdims=True) * inv_k
        normed = h_f32 * jax.lax.rsqrt(mean_sq + eps) * w_ref[0:1, :]
        if normed_ref is not None:
            normed_ref[...] = normed.astype(out_dtype)

        max_abs = jnp.max(jnp.abs(normed), axis=-1, keepdims=True)
        safe_max = jnp.maximum(max_abs, _MIN_SCALE)
        scale = safe_max * inv_fp8_max
        xq_ref[...] = jnp.clip(
            normed * (fp8_max / safe_max), -fp8_max, fp8_max
        ).astype(quant_dtype)
        xs_ref[...] = jnp.broadcast_to(scale, (tile_bm, _SCALE_LANES))

    tile_spec = pl.BlockSpec((tile_bm, k), lambda i: (i, 0))
    scale_spec = pl.BlockSpec((tile_bm, _SCALE_LANES), lambda i: (i, 0))
    in_specs = [tile_spec, pl.BlockSpec((16, k), lambda i: (0, 0))]
    call_args: list[jax.Array] = [x_pad, w_2d]
    if residual is not None:
        in_specs.append(tile_spec)
        call_args.append(_pad_rows(residual, tile_bm))

    out_shapes = [
        jax.ShapeDtypeStruct((m_pad, k), quant_dtype),
        jax.ShapeDtypeStruct((m_pad, _SCALE_LANES), jnp.float32),
    ]
    out_specs = [tile_spec, scale_spec]
    if has_res:
        out_shapes.append(jax.ShapeDtypeStruct((m_pad, k), out_dtype))
        out_specs.append(tile_spec)
    if return_normed:
        out_shapes.append(jax.ShapeDtypeStruct((m_pad, k), out_dtype))
        out_specs.append(tile_spec)

    outs = pl.pallas_call(
        _kernel,
        out_shape=out_shapes,
        grid=(m_pad // tile_bm,),
        in_specs=tuple(in_specs),
        out_specs=tuple(out_specs),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_add_rmsnorm_fp8_quant",
    )(*call_args)

    res_out = outs[2][:m_orig] if has_res else None
    normed_out = outs[2 + int(has_res)][:m_orig] if return_normed else None
    return outs[0][:m_orig], outs[1][:m_orig, 0:1], res_out, normed_out


# ---------------------------------------------------------------------------
# Fused GDN RMSNormGated + SiLU/Sigmoid gate + dynamic per-row FP8 quant
# ---------------------------------------------------------------------------

_DEFAULT_GATED_BM = 32


def _xla_rmsnorm_gated_fp8_quant(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    norm_before_gate: bool,
    activation: str,
    quant_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Pure-XLA reference / fallback for `fused_rmsnorm_gated_fp8_quant`."""
    m, h, d = x.shape
    x_f32 = x.astype(jnp.float32)
    z_f32 = z.astype(jnp.float32)
    w_f32 = weight.astype(jnp.float32).reshape(1, 1, d)

    act_z = (
        jax.nn.sigmoid(z_f32)
        if activation == "sigmoid"
        else z_f32 * jax.nn.sigmoid(z_f32)
    )
    if not norm_before_gate:
        x_f32 = x_f32 * act_z

    mean_sq = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    out = x_f32 * jax.lax.rsqrt(mean_sq + eps) * w_f32

    if norm_before_gate:
        out = out * act_z

    return quantize_block(out.reshape(m, h * d), axis=1, target_dtype=quant_dtype)


def fused_rmsnorm_gated_fp8_quant(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    activation: str = "swish",
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    bm: int | None = None,
    vmem_capacity_bytes: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuses GDN `RMSNormGated(x, z, weight)` + dynamic per-row FP8 quant.

    Args:
      x: ``[M, H, D]`` in ``bfloat16`` (GDN attention output).
      z: ``[M, H, D]`` in ``bfloat16`` (gate tensor).
      weight: ``[D]`` per-head RMSNorm weight.
      eps: RMSNorm epsilon.
      norm_before_gate: Apply RMSNorm before multiplying by ``act(z)``.
      activation: ``"swish"`` (SiLU) or ``"sigmoid"``.
      quant_dtype: Target 1-byte FP8 dtype (default ``float8_e4m3fn``).
      bm: Optional row tile override (multiple of 32).
      vmem_capacity_bytes: Optional VMEM capacity override.

    Returns:
      ``(x_q, x_scale)`` where ``x_q`` is ``[M, H*D]`` in ``quant_dtype`` and
      ``x_scale`` is ``[M, 1]`` in ``float32``.
    """
    if x.ndim != 3 or z.shape != x.shape:
        raise ValueError(
            f"Expected 3D x, z of identical shape [M, H, D], "
            f"got x={x.shape}, z={z.shape}"
        )
    m_orig, h, d = x.shape
    k = h * d
    if weight.shape != (d,):
        raise ValueError(f"Expected 1D weight of shape ({d},), got {weight.shape}")
    _validate_fp8_dtype(quant_dtype, caller="fused_rmsnorm_gated_fp8_quant")
    if vmem_capacity_bytes < 0:
        raise ValueError(
            f"vmem_capacity_bytes must be >= 0, got {vmem_capacity_bytes}"
        )

    if (
        jax.default_backend() != "tpu"
        or k < _LANE_ALIGN
        or k % _LANE_ALIGN != 0
        or d < _LANE_ALIGN
    ):
        return _xla_rmsnorm_gated_fp8_quant(
            x,
            z,
            weight,
            eps=eps,
            norm_before_gate=norm_before_gate,
            activation=activation,
            quant_dtype=quant_dtype,
        )

    if vmem_capacity_bytes == 0:
        vmem_capacity_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)

    if bm is not None and bm > 0:
        if bm % _FP8_M_ALIGN != 0:
            raise ValueError(
                f"bm must be a multiple of {_FP8_M_ALIGN}, got bm={bm}"
            )
        tile_bm = bm
    else:
        tile_bm = _DEFAULT_GATED_BM
    x_2d = _pad_rows(x.reshape(m_orig, k), tile_bm)
    z_2d = _pad_rows(z.reshape(m_orig, k), tile_bm)
    m_pad = x_2d.shape[0]
    w_2d = jnp.broadcast_to(weight.astype(jnp.float32)[None, :], (16, d))

    inv_d = 1.0 / float(d)
    fp8_max = float(jnp.finfo(quant_dtype).max)
    inv_fp8_max = 1.0 / fp8_max

    def _kernel(x_ref, z_ref, w_ref, xq_ref, xs_ref):
        x_f32 = x_ref[...].reshape(tile_bm, h, d).astype(jnp.float32)
        z_f32 = z_ref[...].reshape(tile_bm, h, d).astype(jnp.float32)
        w_f32 = w_ref[0:1, :].reshape(1, 1, d)

        if activation == "sigmoid":
            act_z = jax.nn.sigmoid(z_f32)
        else:
            act_z = z_f32 * jax.nn.sigmoid(z_f32)

        if not norm_before_gate:
            x_f32 = x_f32 * act_z

        mean_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) * inv_d
        out = x_f32 * jax.lax.rsqrt(mean_sq + eps) * w_f32

        if norm_before_gate:
            out = out * act_z

        out_2d = out.reshape(tile_bm, k)
        max_abs = jnp.max(jnp.abs(out_2d), axis=-1, keepdims=True)
        safe_max = jnp.maximum(max_abs, _MIN_SCALE)
        scale = safe_max * inv_fp8_max
        inv_scale = fp8_max / safe_max
        xq_ref[...] = jnp.clip(out_2d * inv_scale, -fp8_max, fp8_max).astype(
            quant_dtype
        )
        xs_ref[...] = jnp.broadcast_to(scale, (tile_bm, _SCALE_LANES))

    x_q_pad, x_s_pad = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_pad, k), quant_dtype),
            jax.ShapeDtypeStruct((m_pad, _SCALE_LANES), jnp.float32),
        ),
        grid=(m_pad // tile_bm,),
        in_specs=(
            pl.BlockSpec((tile_bm, k), lambda i: (i, 0)),
            pl.BlockSpec((tile_bm, k), lambda i: (i, 0)),
            pl.BlockSpec((16, d), lambda i: (0, 0)),
        ),
        out_specs=(
            pl.BlockSpec((tile_bm, k), lambda i: (i, 0)),
            pl.BlockSpec((tile_bm, _SCALE_LANES), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name="fused_rmsnorm_gated_fp8_quant",
    )(x_2d, z_2d, w_2d)

    return x_q_pad[:m_orig], x_s_pad[:m_orig, 0:1]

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
"""Zero-unpack zero-``scf.for`` block-K Pallas ``Wqkv`` kernels for FSDP Ulysses.

``ERGO_WQKV_FSDP_ZERO_UNPACK=bf16|fp8`` (default OFF):
Eliminates the per-layer standalone ``pallas_rowpacked_i32_to_u8`` HBM unpack
pass inside ``ulysses_wqkv_compute_bf16`` and ``ulysses_wqkv_compute_prequant``
by reading row-packed ``int32[K//4, N]`` weights directly via zero-cycle
``w_ref.bitcast(jnp.uint8)`` inside a straight-line ``scf.for=0`` unrolled
block-K Pallas kernel with ``grid_m=1`` (single HBM weight stream across
production buckets ``ts in {576, 1088, 1600, 2112}``).

Modes (``ERGO_WQKV_FSDP_ZERO_UNPACK``):
  - ``0`` / ``off`` (default): unchanged stock unpack + XLA matmul.
  - ``1`` / ``on`` / ``bf16``: zero-unpack W8A16 (``0-ULP``/``<=1 BF16 ULP``) on
    ``ulysses_wqkv_compute_bf16`` and zero-unpack W8A8 FP8xFP8 on
    ``ulysses_wqkv_compute_prequant``.
  - ``fp8``: zero-unpack W8A8 FP8xFP8 on both ``prequant`` and ``bf16`` (on-the-
    fly per-row E4M3FN activation quantization, unlocking 2x FP8 MXU while
    keeping Ulysses QKV A2A in 0-ULP BF16!).
"""

from __future__ import annotations

import os

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def wqkv_fsdp_zero_unpack_mode() -> str:
    """Parse ``ERGO_WQKV_FSDP_ZERO_UNPACK`` (default ``'off'``): ``off|bf16|fp8``."""
    raw = os.environ.get("ERGO_WQKV_FSDP_ZERO_UNPACK", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "bf16", "w8a16"):
        return "bf16"
    if raw in ("fp8", "w8a8"):
        return "fp8"
    raise ValueError(
        f"Unsupported ERGO_WQKV_FSDP_ZERO_UNPACK={raw!r}; expected off|bf16|fp8"
    )


def _select_wqkv_tile(
    m: int, k: int, n: int, *, x_elem_bytes: int, out_elem_bytes: int = 2
) -> tuple[int, int, int, int, int, int]:
    """Select ``(bm, m_pad, bn, bk, m_sub, n_sub)`` keeping ``grid_m=1`` <= 44 MiB.

    Prefers ``m_sub >= 224`` for full TPU7x ``256x256`` MXU utilization with
    minimal padding (exact 0-pad on ``m in {576, 1600, 2112}`` and 2.9% on
    ``m = 1088``) and ``grid_m = 1`` so the 80 MiB ``w_full_i32`` tensor is read
    from HBM exactly once per layer.
    """
    if m <= 320:
        m_pad = ((m + 31) // 32) * 32
        m_sub = m_pad
    else:
        best = None
        for cand in (352, 320, 288, 256, 224, 192, 160, 128):
            mp = ((m + cand - 1) // cand) * cand
            nm = mp // cand
            if nm <= 7:
                key = (mp - m, nm, -cand)
                if best is None or key < best[0]:
                    best = (key, cand, mp)
        if best is not None:
            _, m_sub, m_pad = best
        else:
            m_sub = 320
            bm_large = 1600
            m_pad_large = ((m + bm_large - 1) // bm_large) * bm_large
            bn_large = 2048 if n % 2048 == 0 else (1024 if n % 1024 == 0 else 512)
            bk_large = 1024 if k % 1024 == 0 else 512
            n_sub_large = 512 if bn_large % 512 == 0 else 256
            return bm_large, m_pad_large, bn_large, bk_large, m_sub, n_sub_large

    def _vmem(bm_: int, bn_: int, bk_: int) -> int:
        x_sc_b = 2 * bm_ * 128 * 4 if x_elem_bytes == 1 else 0
        return (
            bm_ * bn_ * 4                 # acc_ref (f32)
            + 2 * bm_ * bk_ * x_elem_bytes  # x_ref (bf16 or u8, double-buffered)
            + x_sc_b                      # xsc_ref (f32, double-buffered for fp8)
            + 2 * bk_ * bn_ * 1           # w_ref (i32/u8, double-buffered)
            + 2 * 8 * bn_ * 4             # s_ref (f32, double-buffered)
            + 2 * bm_ * bn_ * out_elem_bytes  # o_ref (double-buffered)
        )

    vmem_target = 44 * 1024 * 1024
    bn_cands = tuple(b for b in (2048, 1024, 512) if n % b == 0)
    bk_cands = tuple(b for b in (1024, 512) if k % b == 0)
    for bn in bn_cands:
        n_sub = 512 if bn % 512 == 0 else 256
        for bk in bk_cands:
            if _vmem(m_pad, bn, bk) <= vmem_target:
                return m_pad, m_pad, bn, bk, m_sub, n_sub
    bn = bn_cands[-1]
    n_sub = 512 if bn % 512 == 0 else 256
    bk = bk_cands[-1]
    bm = ((m_pad // 2 + m_sub - 1) // m_sub) * m_sub
    m_pad2 = ((m + bm - 1) // bm) * bm
    return bm, m_pad2, bn, bk, m_sub, n_sub


def supports_wqkv_zero_unpack(m: int, k: int, n: int) -> bool:
    """Whether ``(m, k, n)`` is supported by zero-unpack block-K Pallas Wqkv."""
    return m > 0 and k >= 512 and k % 512 == 0 and n >= 512 and n % 512 == 0


def pallas_wqkv_zero_unpack_w8a16(
    x_bf16: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    *,
    out_dtype=jnp.bfloat16,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Zero-unpack zero-``scf.for`` W8A16 ``Wqkv`` consuming ``int32[K//4, N]``."""
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    w_is_row_i32 = w_q.dtype == jnp.int32
    k2 = int(w_q.shape[0]) * 4 if w_is_row_i32 else int(w_q.shape[0])
    n = int(w_q.shape[1])
    if ((k2 < k or int(w_q.shape[0]) % 8 != 0) if w_is_row_i32 else (k != k2)) or int(w_s.shape[0]) != n:
        raise ValueError(
            f"Incompatible shapes for wqkv_zero_unpack_w8a16: "
            f"x={x_bf16.shape}, w={w_q.shape}/{w_q.dtype}, s={w_s.shape}"
        )
    if not supports_wqkv_zero_unpack(m, k, n):
        raise ValueError(f"Unsupported dims for wqkv_zero_unpack_w8a16: m={m}, k={k}, n={n}")

    bm, m_pad, bn, bk, m_sub, n_sub = _select_wqkv_tile(
        m, k, n, x_elem_bytes=2, out_elem_bytes=jnp.dtype(out_dtype).itemsize
    )
    n_k_blocks = k // bk
    k_sub = 512 if bk % 512 == 0 else bk
    n_k_sub = bk // k_sub
    grid_m = m_pad // bm
    grid_n = n // bn
    n_m = bm // m_sub
    n_n = bn // n_sub

    x_cast = x_bf16.astype(jnp.bfloat16)
    x_in = jnp.pad(x_cast, ((0, m_pad - m), (0, 0))) if m_pad > m else x_cast
    w_in = (
        jax.lax.bitcast_convert_type(w_q, jnp.uint8)
        if w_q.dtype == jnp.float8_e4m3fn
        else w_q
    )
    w_s_8 = jnp.broadcast_to(w_s.astype(jnp.float32)[None, :], (8, n))

    def _body(x_ref, w_ref, s_ref, o_ref, acc_ref):
        ki = pl.program_id(2)
        w_u8_ref = w_ref.bitcast(jnp.uint8) if w_is_row_i32 else w_ref

        @pl.when(ki == 0)
        def _zero():
            for mi in range(n_m):
                msl = pl.ds(mi * m_sub, m_sub)
                for ni in range(n_n):
                    acc_ref[msl, pl.ds(ni * n_sub, n_sub)] = jnp.zeros(
                        (m_sub, n_sub), dtype=jnp.float32
                    )

        for ni in range(n_n):
            nsl = pl.ds(ni * n_sub, n_sub)
            for ks in range(n_k_sub):
                ksl = pl.ds(ks * k_sub, k_sub)
                w_bf16 = jax.lax.bitcast_convert_type(
                    w_u8_ref[ksl, nsl], jnp.float8_e4m3fn
                ).astype(jnp.bfloat16)
                for mi in range(n_m):
                    msl = pl.ds(mi * m_sub, m_sub)
                    xk = x_ref[msl, ksl]
                    part = jax.lax.dot_general(
                        xk,
                        w_bf16,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    acc_ref[msl, nsl] = acc_ref[msl, nsl] + part

        @pl.when(ki == n_k_blocks - 1)
        def _epilogue():
            for ni in range(n_n):
                nsl = pl.ds(ni * n_sub, n_sub)
                s_vec = s_ref[0:1, nsl]
                for mi in range(n_m):
                    msl = pl.ds(mi * m_sub, m_sub)
                    o_ref[msl, nsl] = (acc_ref[msl, nsl] * s_vec).astype(out_dtype)

    w_spec = (
        pl.BlockSpec((bk // 4, bn), lambda mi, ni, ki: (ki, ni))
        if w_is_row_i32
        else pl.BlockSpec((bk, bn), lambda mi, ni, ki: (ki, ni))
    )
    out = pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(grid_m, grid_n, n_k_blocks),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda mi, ni, ki: (mi, ki)),
                w_spec,
                pl.BlockSpec((8, bn), lambda mi, ni, ki: (0, ni)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda mi, ni, ki: (mi, ni)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
        name=(
            f"ergo_wqkv_zero_unpack_w8a16_bk{bk}_m{bm}_n{bn}"
            f"{'_s32' if w_is_row_i32 else ''}"
        ),
    )(x_in, w_in, w_s_8)
    return out[:m] if m_pad > m else out


def pallas_wqkv_zero_unpack_prequant(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    *,
    out_dtype=jnp.bfloat16,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Zero-unpack zero-``scf.for`` W8A8 FP8xFP8 ``Wqkv`` consuming ``int32[K//4, N]``."""
    m, k = int(x_q.shape[0]), int(x_q.shape[1])
    w_is_row_i32 = w_q.dtype == jnp.int32
    k2 = int(w_q.shape[0]) * 4 if w_is_row_i32 else int(w_q.shape[0])
    n = int(w_q.shape[1])
    if ((k2 < k or int(w_q.shape[0]) % 8 != 0) if w_is_row_i32 else (k != k2)) or int(w_s.shape[0]) != n:
        raise ValueError(
            f"Incompatible shapes for wqkv_zero_unpack_prequant: "
            f"x_q={x_q.shape}, x_scale={x_scale.shape}, w={w_q.shape}, s={w_s.shape}"
        )
    if not supports_wqkv_zero_unpack(m, k, n):
        raise ValueError(f"Unsupported dims for wqkv_zero_unpack_prequant: m={m}, k={k}, n={n}")

    bm, m_pad, bn, bk, m_sub, n_sub = _select_wqkv_tile(
        m, k, n, x_elem_bytes=1, out_elem_bytes=jnp.dtype(out_dtype).itemsize
    )
    n_k_blocks = k // bk
    k_sub = 512 if bk % 512 == 0 else bk
    n_k_sub = bk // k_sub
    grid_m = m_pad // bm
    grid_n = n // bn
    n_m = bm // m_sub
    n_n = bn // n_sub

    x_u8 = (
        jax.lax.bitcast_convert_type(x_q, jnp.uint8)
        if x_q.dtype == jnp.float8_e4m3fn
        else x_q
    )
    x_in = jnp.pad(x_u8, ((0, m_pad - m), (0, 0))) if m_pad > m else x_u8
    x_sc_f32 = x_scale.reshape(m, 1).astype(jnp.float32)
    x_sc_pad = jnp.pad(x_sc_f32, ((0, m_pad - m), (0, 0))) if m_pad > m else x_sc_f32
    x_sc_128 = jnp.broadcast_to(x_sc_pad, (m_pad, 128))
    w_in = (
        jax.lax.bitcast_convert_type(w_q, jnp.uint8)
        if w_q.dtype == jnp.float8_e4m3fn
        else w_q
    )
    w_s_8 = jnp.broadcast_to(w_s.astype(jnp.float32)[None, :], (8, n))

    def _body(x_ref, xsc_ref, w_ref, s_ref, o_ref, acc_ref):
        ki = pl.program_id(2)
        w_u8_ref = w_ref.bitcast(jnp.uint8) if w_is_row_i32 else w_ref

        @pl.when(ki == 0)
        def _zero():
            for mi in range(n_m):
                msl = pl.ds(mi * m_sub, m_sub)
                for ni in range(n_n):
                    acc_ref[msl, pl.ds(ni * n_sub, n_sub)] = jnp.zeros(
                        (m_sub, n_sub), dtype=jnp.float32
                    )

        for ni in range(n_n):
            nsl = pl.ds(ni * n_sub, n_sub)
            for ks in range(n_k_sub):
                ksl = pl.ds(ks * k_sub, k_sub)
                w_fp8 = jax.lax.bitcast_convert_type(
                    w_u8_ref[ksl, nsl], jnp.float8_e4m3fn
                )
                for mi in range(n_m):
                    msl = pl.ds(mi * m_sub, m_sub)
                    xk = jax.lax.bitcast_convert_type(
                        x_ref[msl, ksl], jnp.float8_e4m3fn
                    )
                    part = jax.lax.dot_general(
                        xk,
                        w_fp8,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    acc_ref[msl, nsl] = acc_ref[msl, nsl] + part

        @pl.when(ki == n_k_blocks - 1)
        def _epilogue():
            n_rep = n_sub // 128
            for ni in range(n_n):
                nsl = pl.ds(ni * n_sub, n_sub)
                s_vec = s_ref[0:1, nsl]
                for mi in range(n_m):
                    msl = pl.ds(mi * m_sub, m_sub)
                    xsc_128 = xsc_ref[msl, :]
                    xsc = (
                        jnp.concatenate([xsc_128] * n_rep, axis=1)
                        if n_rep > 1
                        else xsc_128
                    )
                    o_ref[msl, nsl] = ((acc_ref[msl, nsl] * xsc) * s_vec).astype(
                        out_dtype
                    )

    w_spec = (
        pl.BlockSpec((bk // 4, bn), lambda mi, ni, ki: (ki, ni))
        if w_is_row_i32
        else pl.BlockSpec((bk, bn), lambda mi, ni, ki: (ki, ni))
    )
    out = pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(grid_m, grid_n, n_k_blocks),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda mi, ni, ki: (mi, ki)),
                pl.BlockSpec((bm, 128), lambda mi, ni, ki: (mi, 0)),
                w_spec,
                pl.BlockSpec((8, bn), lambda mi, ni, ki: (0, ni)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda mi, ni, ki: (mi, ni)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
        name=(
            f"ergo_wqkv_zero_unpack_fp8_bk{bk}_m{bm}_n{bn}"
            f"{'_s32' if w_is_row_i32 else ''}"
        ),
    )(x_in, x_sc_128, w_in, w_s_8)
    return out[:m] if m_pad > m else out


def quantize_rows_e4m3fn(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row dynamic E4M3FN quantization matching ``xla_quantized_matmul``."""
    xf = x_bf16.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    scale = jnp.where(amax > 0.0, amax / jnp.float32(448.0), jnp.float32(1.0))
    inv_scale = jnp.where(amax > 0.0, jnp.float32(448.0) / amax, jnp.float32(0.0))
    x_q = jnp.clip(xf * inv_scale, -448.0, 448.0).astype(jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(x_q, jnp.uint8), scale

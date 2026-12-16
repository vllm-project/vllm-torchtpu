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
"""Opt-in fused Pallas kernel for the Ergo sublayer boundary (R-5).

``ERGO_FUSED_RESIDUAL_RMSNORM=1`` (default off) runs ``ergo_residual_norm``
(optional shared-expert RMSNorm + add, post-sublayer RMSNorm, gated FP32
residual mix and the next sublayer's input RMSNorm) as one row-tiled Pallas
kernel. Each row block is read from HBM once and both outputs are written once,
instead of the several XLA fusions that each re-stream the FP32
``[T, H]`` intermediates.

The kernel mirrors the PyTorch reference op for op in FP32, including the BF16
roundings, the left-to-right multiply order and the ``mean = sum / H``
reductions. Lane reductions and the EUP ``sqrt`` / ``rsqrt`` may round
differently from XLA's fusions, so results are FP32-close rather than
guaranteed bitwise.
"""

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_ENV = "ERGO_FUSED_RESIDUAL_RMSNORM"
_ENV_V2 = "ERGO_FUSED_RESIDUAL_RMSNORM_V2"
_ENV_FP8_QUANT = "ERGO_FRN_V2_FUSED_FP8_QUANT"
_ENV_V2_FAST = "ERGO_FRN_V2_FAST"
_ROW_TILE = 32
_ROW_TILE_V2 = 16
_COL_TILE_V2 = 512
_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN = -448.0
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def fused_residual_norm_enabled() -> bool:
    """Whether ``ERGO_FUSED_RESIDUAL_RMSNORM`` is on (read at call/trace time)."""
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def fused_residual_norm_v2_enabled() -> bool:
    """Opt-in zero-spill column-tiled + rsqrt kernel (default off)."""
    return os.environ.get(_ENV_V2, "0").strip().lower() in ("1", "true", "yes", "on")


def fused_residual_norm_fp8_quant_enabled() -> bool:
    """Opt-in fused per-row FP8 E4M3FN activation quantize inside FRN_V2 (default off)."""
    return (
        fused_residual_norm_enabled()
        and fused_residual_norm_v2_enabled()
        and os.environ.get(_ENV_FP8_QUANT, "0").strip().lower()
        in ("1", "true", "yes", "on")
    )


def fused_residual_norm_v2_fast_enabled() -> bool:
    """Opt-in (default OFF): zero-scf.for fast FRN_V2 / FRN_V2_FP8.

    Stays 100% unrolled (``scf.for = 0``, avoiding rolled loop overhead)
    ``scf.for = 5`` regression) at native ``tm=32, col_tile=256`` (``maxV=8V,
    gt32=0, bf8=0``), hoists ``inv_scale = 1.0 / scale`` once per tile
    (``divf: 33 -> 1``), and folds ``ss_128`` / ``amax_128`` elementwise across
    all 128-lane blocks before executing 1 cross-lane XLU reduction per norm /
    amax (``vred: 96/128 -> 3/4``, 32x fewer XLU stalls).
    """
    return os.environ.get(_ENV_V2_FAST, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _kernel(*refs: Any, eps: float, has_shared: bool) -> None:
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    b = b_ref[...].astype(jnp.float32)
    if has_shared:
        s = s_ref[...].astype(jnp.float32)
        s_rms = jnp.sqrt(jnp.mean(s * s, axis=-1, keepdims=True) + eps)
        s = (s / s_rms * ss_ref[...]).astype(branch_dtype).astype(jnp.float32)
        b = (b + s).astype(branch_dtype).astype(jnp.float32)
    b_rstd = jax.lax.rsqrt(jnp.mean(b * b, axis=-1, keepdims=True) + eps)
    b = b * b_rstd * pw_ref[...]
    residual_out = bc_ref[...] * b + rc_ref[...] * r_ref[...].astype(jnp.float32)
    next_rstd = jax.lax.rsqrt(
        jnp.mean(residual_out * residual_out, axis=-1, keepdims=True) + eps
    )
    ro_ref[...] = residual_out
    n_ref[...] = (residual_out * next_rstd * nw_ref[...]).astype(n_ref.dtype)


def _kernel_v2(
    *refs: Any, eps: float, has_shared: bool, hidden: int, col_tile: int
) -> None:
    """Column-tiled zero-spill variant (<= 26 live VREGs, rsqrt on shared).

    Stock ``_kernel`` materializes full ``(32, 8192)`` FP32 arrays (~256 VREGs
    each, ~1024 VREGs live -> heavy VREG-to-VMEM spills) and computes
    elementwise FP32 division ``s / sqrt(...)`` on the shared branch. Tiling
    across ``col_tile=512`` with ``tm=16`` keeps peak live VREGs <= 26, uses
    ``rsqrt`` on all 3 RMSNorms, halves double-buffered VMEM, and halves the
    DMA pipeline bubble at ``T=144..384``.
    """
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        s_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(s_c * s_c, axis=-1, keepdims=True)
            s_ss = part if s_ss is None else (s_ss + part)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc]
            ).astype(branch_dtype).astype(jnp.float32)
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            # Reuse output VMEM buffer n_ref as scratch for the summed branch
            # (overwritten with next_input in pass 4 before DMA store).
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)
    else:
        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        part = jnp.sum(res_c * res_c, axis=-1, keepdims=True)
        res_ss = part if res_ss is None else (res_ss + part)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        n_ref[:, sc] = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(n_ref.dtype)


def _kernel_v2_fp8(
    *refs: Any,
    eps: float,
    has_shared: bool,
    hidden: int,
    col_tile: int,
    emit_bf16: bool,
) -> None:
    """FRN_V2 + bit-exact per-row FP8 E4M3FN activation quantize (0-ULP vs quantize_block).

    Accumulates per-row ``amax`` while computing the BF16 ``next_input`` tile in
    ``n_ref`` (VMEM output when ``emit_bf16=True``, VMEM scratch when
    ``emit_bf16=False``), then quantizes ``n_ref`` directly from VMEM into
    ``q_ref`` (uint8 FP8 bits) and ``sc_ref`` (f32 per-row scale), eliminating
    the separate HBM re-read + quantize fusion before SP FP8 AG / ``wqkv_rep``.
    """
    if has_shared:
        if emit_bf16:
            (
                b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, n_ref, q_ref, sc_ref,
            ) = refs
        else:
            (
                b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, q_ref, sc_ref, n_ref,
            ) = refs
    else:
        if emit_bf16:
            (
                b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, n_ref, q_ref, sc_ref,
            ) = refs
        else:
            (
                b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, q_ref, sc_ref, n_ref,
            ) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        s_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(s_c * s_c, axis=-1, keepdims=True)
            s_ss = part if s_ss is None else (s_ss + part)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc]
            ).astype(branch_dtype).astype(jnp.float32)
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)
    else:
        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        part = jnp.sum(res_c * res_c, axis=-1, keepdims=True)
        res_ss = part if res_ss is None else (res_ss + part)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    amax = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        nv = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(branch_dtype)
        n_ref[:, sc] = nv
        am = jnp.max(jnp.abs(nv.astype(jnp.float32)), axis=-1, keepdims=True)
        amax = am if amax is None else jnp.maximum(amax, am)

    dmax = jnp.float32(_FP8_E4M3_MAX)
    dmin = jnp.float32(_FP8_E4M3_MIN)
    scale = amax / dmax
    scale = jnp.where(scale == 0.0, jnp.float32(1.0), scale)
    sc_ref[...] = scale

    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        nv_f = n_ref[:, sc].astype(jnp.float32)
        qf = jnp.clip(nv_f / scale, dmin, dmax).astype(jnp.float8_e4m3fn)
        q_ref[:, sc] = jax.lax.bitcast_convert_type(qf, jnp.uint8)


def _fold_128_sum(sq: jax.Array, acc: jax.Array | None, col_tile: int) -> jax.Array:
    """Fold ``(tm, col_tile)`` FP32 tensor into ``(tm, 128)`` via VPU adds."""
    n_blocks = col_tile // 128
    if n_blocks == 2:
        chunk = sq[:, 0:128] + sq[:, 128:256]
    elif n_blocks == 4:
        chunk = (sq[:, 0:128] + sq[:, 128:256]) + (sq[:, 256:384] + sq[:, 384:512])
    else:
        chunk = sq[:, 0:128]
        for b in range(1, n_blocks):
            chunk = chunk + sq[:, b * 128 : (b + 1) * 128]
    return chunk if acc is None else (acc + chunk)


def _fold_128_max(ax: jax.Array, acc: jax.Array | None, col_tile: int) -> jax.Array:
    """Fold ``(tm, col_tile)`` FP32 tensor into ``(tm, 128)`` via VPU maximums."""
    n_blocks = col_tile // 128
    if n_blocks == 2:
        chunk = jnp.maximum(ax[:, 0:128], ax[:, 128:256])
    elif n_blocks == 4:
        chunk = jnp.maximum(
            jnp.maximum(ax[:, 0:128], ax[:, 128:256]),
            jnp.maximum(ax[:, 256:384], ax[:, 384:512]),
        )
    else:
        chunk = ax[:, 0:128]
        for b in range(1, n_blocks):
            chunk = jnp.maximum(chunk, ax[:, b * 128 : (b + 1) * 128])
    return chunk if acc is None else jnp.maximum(acc, chunk)


def _kernel_v2_fast(
    *refs: Any, eps: float, has_shared: bool, hidden: int, col_tile: int
) -> None:
    """Unrolled ``_kernel_v2`` with 128-lane folded ``vred``."""
    if col_tile % 128 != 0:
        _kernel_v2(
            *refs, eps=eps, has_shared=has_shared, hidden=hidden, col_tile=col_tile
        )
        return
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        s_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            s_ss_128 = _fold_128_sum(s_c * s_c, s_ss_128, col_tile)
        s_ss = jnp.sum(s_ss_128, axis=-1, keepdims=True)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc]
            ).astype(branch_dtype).astype(jnp.float32)
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)
    else:
        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss_128 = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        res_ss_128 = _fold_128_sum(res_c * res_c, res_ss_128, col_tile)
    res_ss = jnp.sum(res_ss_128, axis=-1, keepdims=True)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        n_ref[:, sc] = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(n_ref.dtype)


def _kernel_v2_fp8_fast(
    *refs: Any,
    eps: float,
    has_shared: bool,
    hidden: int,
    col_tile: int,
    emit_bf16: bool,
) -> None:
    """Zero-``scf.for`` fast ``FRN_V2_FP8`` (``divf=1``, 32x fewer ``vred``).

    Eliminates both TPU7x bottlenecks in stock ``_kernel_v2_fp8`` while keeping
    100% unrolled ``scf.for=0`` and ``maxV=8V, gt32=0, bf8=0``:
      1. Hoists ``inv_scale = 1.0 / scale`` once per 32-row tile (``divf: 33 -> 1``),
         replacing 32 slow EUP vector divisions with pure VPU ``mulf``.
      2. Folds ``x * x`` and ``abs(nv)`` elementwise across all 128-lane blocks
         before executing 1 XLU ``vector.multi_reduction`` per norm / amax
         (``vred: 96 -> 3`` for ``sh=0``, ``128 -> 4`` for ``sh=1``).
    """
    if col_tile % 128 != 0:
        _kernel_v2_fp8(
            *refs,
            eps=eps,
            has_shared=has_shared,
            hidden=hidden,
            col_tile=col_tile,
            emit_bf16=emit_bf16,
        )
        return
    if has_shared:
        if emit_bf16:
            (
                b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, n_ref, q_ref, sc_ref,
            ) = refs
        else:
            (
                b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, q_ref, sc_ref, n_ref,
            ) = refs
    else:
        if emit_bf16:
            (
                b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, n_ref, q_ref, sc_ref,
            ) = refs
        else:
            (
                b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref,
                ro_ref, q_ref, sc_ref, n_ref,
            ) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    inv_h = jnp.float32(1.0 / hidden)

    if has_shared:
        s_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = s_ref[:, sc].astype(jnp.float32)
            s_ss_128 = _fold_128_sum(s_c * s_c, s_ss_128, col_tile)
        s_ss = jnp.sum(s_ss_128, axis=-1, keepdims=True)
        s_rstd = jax.lax.rsqrt(s_ss * inv_h + eps)

        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                s_ref[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc]
            ).astype(branch_dtype).astype(jnp.float32)
            b_c = (b_ref[:, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            n_ref[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)
    else:
        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = b_ref[:, sc].astype(jnp.float32)
            b_ss_128 = _fold_128_sum(b_f * b_f, b_ss_128, col_tile)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)

    b_rstd = jax.lax.rsqrt(b_ss * inv_h + eps)
    b_src = n_ref if has_shared else b_ref

    res_ss_128 = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        b_n = b_src[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * r_ref[:, sc].astype(jnp.float32)
        ro_ref[:, sc] = res_c
        res_ss_128 = _fold_128_sum(res_c * res_c, res_ss_128, col_tile)
    res_ss = jnp.sum(res_ss_128, axis=-1, keepdims=True)

    next_rstd = jax.lax.rsqrt(res_ss * inv_h + eps)
    amax_128 = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        nv = (ro_ref[:, sc] * next_rstd * nw_ref[:, sc]).astype(branch_dtype)
        n_ref[:, sc] = nv
        amax_128 = _fold_128_max(jnp.abs(nv.astype(jnp.float32)), amax_128, col_tile)
    amax = jnp.max(amax_128, axis=-1, keepdims=True)

    dmax = jnp.float32(_FP8_E4M3_MAX)
    dmin = jnp.float32(_FP8_E4M3_MIN)
    scale_raw = amax * jnp.float32(1.0 / _FP8_E4M3_MAX)
    # Guard subnormal scale_raw (<= 1e-37) so inv_scale = 1.0 / scale is always
    # strictly finite (prevents +inf * 0.0 = NaN on zero entries in subnormal rows).
    scale = jnp.where(scale_raw > jnp.float32(1e-37), scale_raw, jnp.float32(1.0))
    inv_scale = jnp.float32(1.0) / scale
    sc_ref[...] = scale

    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        nv_f = n_ref[:, sc].astype(jnp.float32)
        qf = jnp.clip(nv_f * inv_scale, dmin, dmax).astype(jnp.float8_e4m3fn)
        q_ref[:, sc] = jax.lax.bitcast_convert_type(qf, jnp.uint8)


def fused_residual_norm_fp8_jax(
    branch: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    branch_coef: jax.Array,
    residual_coef: jax.Array,
    next_weight: jax.Array,
    shared: jax.Array | None = None,
    shared_scale: jax.Array | None = None,
    *,
    eps: float,
    emit_bf16: bool = True,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, ...]:
    """FRN_V2 + fused per-row FP8 E4M3FN activation quantize.

    Returns ``(residual_out, next_bf16, next_q_u8, next_scale_f32)`` when
    ``emit_bf16=True`` or ``(residual_out, next_q_u8, next_scale_f32)`` when
    ``emit_bf16=False``.
    """
    rows, hidden = int(branch.shape[0]), int(branch.shape[1])
    has_shared = shared is not None
    # Prefer tm=32 (native 4-pack (8,128)(4,1) uint8 tiling on TPU7x) with
    # col_tile=256 (8 VREGs, identical VREG pressure to tm=16 x col_tile=512).
    if rows >= 32 and rows % 32 == 0:
        tm = 32
        col_tile = 256 if (hidden % 256 == 0) else hidden
    else:
        tm = rows if rows <= _ROW_TILE_V2 else _ROW_TILE_V2
        col_tile = _COL_TILE_V2 if (hidden % _COL_TILE_V2 == 0) else hidden
    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    vec_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    sc_spec = pl.BlockSpec((tm, 1), lambda i: (i, 0))

    def vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    inputs = [branch, residual]
    in_specs = [row_spec, row_spec]
    if has_shared:
        assert shared_scale is not None
        inputs += [shared, vec(shared_scale)]
        in_specs += [row_spec, vec_spec]
    inputs += [vec(post_weight), vec(branch_coef), vec(residual_coef), vec(next_weight)]
    in_specs += [vec_spec] * 4

    if emit_bf16:
        out_specs = [row_spec, row_spec, row_spec, sc_spec]
        out_shape = [
            jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, hidden), branch.dtype),
            jax.ShapeDtypeStruct((rows, hidden), jnp.uint8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ]
        scratch_shapes = []
    else:
        out_specs = [row_spec, row_spec, sc_spec]
        out_shape = [
            jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, hidden), jnp.uint8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ]
        scratch_shapes = [pltpu.VMEM((tm, hidden), branch.dtype)]

    use_fast = fused_residual_norm_v2_fast_enabled()
    kernel_fn = functools.partial(
        _kernel_v2_fp8_fast if use_fast else _kernel_v2_fp8,
        eps=float(eps),
        has_shared=has_shared,
        hidden=hidden,
        col_tile=int(col_tile),
        emit_bf16=bool(emit_bf16),
    )
    fast_tag = "_fast" if use_fast else ""
    suffix = ("_shared" if has_shared else "") + ("" if emit_bf16 else "_qonly")
    return pl.pallas_call(
        kernel_fn,
        grid=(pl.cdiv(rows, tm),),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name=f"ergo_fused_residual_norm_v2_fp8{fast_tag}{suffix}",
    )(*inputs)


def fused_residual_norm_jax(
    branch: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    branch_coef: jax.Array,
    residual_coef: jax.Array,
    next_weight: jax.Array,
    shared: jax.Array | None = None,
    shared_scale: jax.Array | None = None,
    *,
    eps: float,
    interpret: bool = False,
    v2: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``[T, H]`` branch / residual -> (``residual_out`` f32, ``next_input`` in branch dtype)."""
    rows, hidden = branch.shape
    has_shared = shared is not None
    use_v2 = fused_residual_norm_v2_enabled() if v2 is None else bool(v2)
    row_tile = _ROW_TILE_V2 if use_v2 else _ROW_TILE
    tm = rows if rows <= row_tile else row_tile
    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    vec_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))

    def vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    inputs = [branch, residual]
    in_specs = [row_spec, row_spec]
    if has_shared:
        assert shared_scale is not None
        inputs += [shared, vec(shared_scale)]
        in_specs += [row_spec, vec_spec]
    inputs += [vec(post_weight), vec(branch_coef), vec(residual_coef), vec(next_weight)]
    in_specs += [vec_spec] * 4
    if use_v2:
        col_tile = _COL_TILE_V2 if (hidden % _COL_TILE_V2 == 0) else hidden
        use_fast = fused_residual_norm_v2_fast_enabled()
        kernel_fn = functools.partial(
            _kernel_v2_fast if use_fast else _kernel_v2,
            eps=float(eps),
            has_shared=has_shared,
            hidden=int(hidden),
            col_tile=int(col_tile),
        )
        fast_tag = "_fast" if use_fast else ""
        name = f"ergo_fused_residual_norm_v2{fast_tag}" + ("_shared" if has_shared else "")
    else:
        kernel_fn = functools.partial(_kernel, eps=float(eps), has_shared=has_shared)
        name = "ergo_fused_residual_norm" + ("_shared" if has_shared else "")
    return pl.pallas_call(
        kernel_fn,
        grid=(pl.cdiv(rows, tm),),
        in_specs=in_specs,
        out_specs=[row_spec, row_spec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, hidden), branch.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name=name,
    )(*inputs)


# Ops built once by ``register_fused_residual_norm_ops`` outside torch.compile.
_ops: dict[str, Any] = {}


def reset() -> None:
    """Drop cached ops (for unit tests / communicator teardown)."""
    _ops.clear()


def register_fused_residual_norm_ops(eps: float) -> bool:
    """Builds the torch custom ops for ``eps``; returns whether they are usable.

    Call at layer init. A model uses one RMSNorm eps; a second, different eps
    keeps using the PyTorch path (returns False).
    """
    want_fp8 = fused_residual_norm_fp8_quant_enabled()
    if _ops:
        if _ops["eps"] != float(eps):
            return False
        if not want_fp8:
            return True
        if _ops.get("fp8_mode") == "v2":
            return True
    import torch
    from torch_tpu._internal import pallas

    eps_f = float(eps)

    if "plain" not in _ops:
        def _plain(
            branch: jax.Array,
            residual: jax.Array,
            post_weight: jax.Array,
            branch_coef: jax.Array,
            residual_coef: jax.Array,
            next_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return fused_residual_norm_jax(
                branch, residual, post_weight, branch_coef, residual_coef, next_weight,
                eps=eps_f,
            )

        def _with_shared(
            branch: jax.Array,
            residual: jax.Array,
            shared: jax.Array,
            shared_scale: jax.Array,
            post_weight: jax.Array,
            branch_coef: jax.Array,
            residual_coef: jax.Array,
            next_weight: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return fused_residual_norm_jax(
                branch, residual, post_weight, branch_coef, residual_coef, next_weight,
                shared=shared, shared_scale=shared_scale, eps=eps_f,
            )

        def _fake(branch: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            del rest
            return (
                branch.new_empty(branch.shape, dtype=torch.float32),
                branch.new_empty(branch.shape, dtype=branch.dtype),
            )

        plain_op = pallas.jax_op("pallas::ergo_fused_residual_norm", _plain)
        plain_op.register_fake(_fake)
        shared_op = pallas.jax_op("pallas::ergo_fused_residual_norm_shared", _with_shared)
        shared_op.register_fake(_fake)
        _ops.update(eps=eps_f, bf16=torch.bfloat16, plain=plain_op, shared=shared_op)

    if want_fp8 and _ops.get("fp8_mode") != "v2":
        if "plain_fp8_v2" not in _ops:
            def _plain_fp8(
                branch: jax.Array,
                residual: jax.Array,
                post_weight: jax.Array,
                branch_coef: jax.Array,
                residual_coef: jax.Array,
                next_weight: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                ro, nxt, q, sc = fused_residual_norm_fp8_jax(
                    branch,
                    residual,
                    post_weight,
                    branch_coef,
                    residual_coef,
                    next_weight,
                    eps=eps_f,
                    emit_bf16=True,
                )
                return ro, nxt, q, sc

            def _fake_plain_fp8(
                branch: torch.Tensor,
                residual: torch.Tensor,
                post_weight: torch.Tensor,
                branch_coef: torch.Tensor,
                residual_coef: torch.Tensor,
                next_weight: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                del residual, post_weight, branch_coef, residual_coef, next_weight
                return (
                    branch.new_empty(branch.shape, dtype=torch.float32),
                    branch.new_empty(branch.shape, dtype=branch.dtype),
                    branch.new_empty(branch.shape, dtype=torch.uint8),
                    branch.new_empty((branch.shape[0], 1), dtype=torch.float32),
                )

            def _plain_fp8_qonly(
                branch: jax.Array,
                residual: jax.Array,
                post_weight: jax.Array,
                branch_coef: jax.Array,
                residual_coef: jax.Array,
                next_weight: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                ro, q, sc = fused_residual_norm_fp8_jax(
                    branch,
                    residual,
                    post_weight,
                    branch_coef,
                    residual_coef,
                    next_weight,
                    eps=eps_f,
                    emit_bf16=False,
                )
                return ro, q, sc

            def _fake_plain_fp8_qonly(
                branch: torch.Tensor,
                residual: torch.Tensor,
                post_weight: torch.Tensor,
                branch_coef: torch.Tensor,
                residual_coef: torch.Tensor,
                next_weight: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                del residual, post_weight, branch_coef, residual_coef, next_weight
                return (
                    branch.new_empty(branch.shape, dtype=torch.float32),
                    branch.new_empty(branch.shape, dtype=torch.uint8),
                    branch.new_empty((branch.shape[0], 1), dtype=torch.float32),
                )

            def _shared_fp8_qonly(
                branch: jax.Array,
                residual: jax.Array,
                shared: jax.Array,
                shared_scale: jax.Array,
                post_weight: jax.Array,
                branch_coef: jax.Array,
                residual_coef: jax.Array,
                next_weight: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                ro, q, sc = fused_residual_norm_fp8_jax(
                    branch,
                    residual,
                    post_weight,
                    branch_coef,
                    residual_coef,
                    next_weight,
                    shared=shared,
                    shared_scale=shared_scale,
                    eps=eps_f,
                    emit_bf16=False,
                )
                return ro, q, sc

            def _fake_shared_fp8_qonly(
                branch: torch.Tensor,
                residual: torch.Tensor,
                shared: torch.Tensor,
                shared_scale: torch.Tensor,
                post_weight: torch.Tensor,
                branch_coef: torch.Tensor,
                residual_coef: torch.Tensor,
                next_weight: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                del residual, shared, shared_scale, post_weight, branch_coef, residual_coef, next_weight
                return (
                    branch.new_empty(branch.shape, dtype=torch.float32),
                    branch.new_empty(branch.shape, dtype=torch.uint8),
                    branch.new_empty((branch.shape[0], 1), dtype=torch.float32),
                )

            plain_fp8_op = pallas.jax_op(
                "pallas::ergo_fused_residual_norm_fp8", _plain_fp8
            )
            plain_fp8_op.register_fake(_fake_plain_fp8)
            plain_fp8_qonly_op = pallas.jax_op(
                "pallas::ergo_fused_residual_norm_fp8_qonly", _plain_fp8_qonly
            )
            plain_fp8_qonly_op.register_fake(_fake_plain_fp8_qonly)
            shared_fp8_qonly_op = pallas.jax_op(
                "pallas::ergo_fused_residual_norm_fp8_shared_qonly", _shared_fp8_qonly
            )
            shared_fp8_qonly_op.register_fake(_fake_shared_fp8_qonly)
            _ops.update(
                plain_fp8_v2=plain_fp8_op,
                plain_fp8_qonly_v2=plain_fp8_qonly_op,
                shared_fp8_qonly_v2=shared_fp8_qonly_op,
            )
        _ops.update(
            fp8_mode="v2",
            plain_fp8=_ops["plain_fp8_v2"],
            plain_fp8_qonly=_ops["plain_fp8_qonly_v2"],
            shared_fp8_qonly=_ops["shared_fp8_qonly_v2"],
        )
    return True


def can_use_fused_residual_norm(branch: Any, eps: float) -> bool:
    """Runtime gate for ``ergo_residual_norm``'s fused path.

    Traced inside the compiled forward, so it reads no environment and imports
    nothing: the ops exist only if the flag was on at layer init, and the
    default (flag off) returns at the first check.
    """
    return (
        bool(_ops)
        and _ops["eps"] == float(eps)
        and branch.device.type == "tpu"
        and branch.ndim == 2
        and branch.dtype == _ops["bf16"]
        and branch.shape[-1] % 128 == 0
    )


def fused_residual_norm(
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    shared: Any = None,
    shared_scale: Any = None,
) -> tuple[Any, Any]:
    """Torch entry point; requires ``can_use_fused_residual_norm`` to be True."""
    if shared is not None:
        return _ops["shared"](
            branch.contiguous(),
            residual.contiguous(),
            shared.contiguous(),
            shared_scale,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
        )
    return _ops["plain"](
        branch.contiguous(),
        residual.contiguous(),
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    )


def can_use_fused_residual_norm_fp8(branch: Any, eps: float) -> bool:
    """Runtime gate for FRN_V2 + fused per-row FP8 quantize (no env/import in trace)."""
    return (
        "plain_fp8" in _ops
        and _ops["eps"] == float(eps)
        and branch.device.type == "tpu"
        and branch.ndim == 2
        and branch.dtype == _ops["bf16"]
        and branch.shape[0] > 0
        and branch.shape[0] % 32 == 0
        and branch.shape[-1] % 128 == 0
    )


def fused_residual_norm_fp8(
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
) -> tuple[Any, Any, Any, Any]:
    """Plain FRN_V2 emitting ``(residual_out, next_bf16, next_q_u8, next_scale)``."""
    return _ops["plain_fp8"](
        branch.contiguous(),
        residual.contiguous(),
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    )


def fused_residual_norm_fp8_qonly(
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    shared: Any = None,
    shared_scale: Any = None,
) -> tuple[Any, Any, Any]:
    """FRN_V2 emitting ``(residual_out, next_q_u8, next_scale)`` without BF16 HBM write."""
    if shared is not None:
        return _ops["shared_fp8_qonly"](
            branch.contiguous(),
            residual.contiguous(),
            shared.contiguous(),
            shared_scale,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
        )
    return _ops["plain_fp8_qonly"](
        branch.contiguous(),
        residual.contiguous(),
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    )

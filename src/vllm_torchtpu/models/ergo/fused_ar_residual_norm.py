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
"""Opt-in fused 16-core ``hier_3stage_zc`` All-Reduce + Ergo Residual/RMSNorm V2.

Gated strictly behind ``ERGO_FUSED_AR_RESIDUAL_NORM=1`` (default OFF).

In Ergo TPU7x 2x2x2 decode (``T in {144, 256, 320, 384, 512, 576}``), every
sublayer (128x/step) runs ``small_all_reduce_hier_3stage_zc[_fp8_dyn]``
followed immediately by ``ergo_fused_residual_norm[_shared]``. Because
``hier_3stage_zc`` already produces the complete reduced ``[T, H]`` BF16 branch
in VMEM (``S(1)``), splitting the two ops forces:
  1. 127x VMEM->HBM spills of ``branch`` (``copy-done.179``, 238 us @ T=256 / ~480 us @ T=512).
  2. 128x separate Pallas kernel launches + full ``branch`` HBM re-reads.
  3. 63x ``T(16,128)S(1) -> T(8,128)`` HBM re-tile copies before ``vmem_moe``
     (``copy.3107.x_ref``, 175 us @ T=256 / ~350 us @ T=512).

This module fuses the zero-spill ``FRN_V2`` epilogue (``r_tile=16``,
``col_tile=512``, <= 26 live VREGs) directly onto the VMEM ``branch_vmem``
output of 16-core ``hier_3stage_zc`` (both BF16 and clip-free E8M0-FP8 dynamic
wire, with and without the shared-expert branch):
  - Prefetches strip 0 of ``residual`` (+ optional ``shared``) from HBM behind
    Steps 1-6 ICI barriers for free.
  - Streams ``residual`` (+ optional ``shared``) from ``pltpu.HBM`` and writes
    ``residual_out`` + ``next_input`` directly to ``pltpu.HBM`` via statically
    indexed double-buffered ``r_tile=16`` async DMAs (+2.66..3.16 MiB VMEM
    total -> 39.16 MiB BF16 / 36.35 MiB E8M0-FP8 at T=576 << 54.40 MiB).
  - Overlaps ICI ``send1..send6`` completion waits behind the FRN_V2 epilogue
    (100% race-free: ``branch_vmem`` is read-only and ``s1..s5`` are untouched).
  - Bit-for-bit (0-ULP) identical to standalone ``hier_3stage_zc[_fp8_dyn]`` +
    ``fused_residual_norm._kernel_v2``.
"""

from __future__ import annotations

import math
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec

from vllm_torchtpu.distributed.small_collectives import all_reduce as small_ar
from vllm_torchtpu.distributed.small_collectives.common import (
    LANES,
    _no_bounds_checks,
    barrier_peers,
    push,
    split_rank,
    wait_bytes_of,
)

_ENV = "ERGO_FUSED_AR_RESIDUAL_NORM"
_ROW_TILE = 16
_COL_TILE = 512
_PLANE_CHIPS = 4
_NUM_CORES = 16
_VMEM_BUDGET_BYTES = 48 * 1024 * 1024
# TPU7x usable VMEM is 63.9 MiB/core, while XLA defaults per-kernel scoped VMEM
# to 32 MiB unless CompilerParams sets vmem_limit_bytes. Setting 44 MiB leaves
# ample MSA headroom while preserving hier_3stage_zc at T=640 FP8 (39.88 MiB)
# and rejecting T=704 (43.56 MiB).
_FUSED_AR_FRN_VMEM_LIMIT_BYTES = 44 * 1024 * 1024
_FUSED_AR_FRN_SCOPED_BUDGET_BYTES = 40 * 1024 * 1024


def fused_ar_residual_norm_enabled() -> bool:
    """Whether ``ERGO_FUSED_AR_RESIDUAL_NORM=1`` is requested (read outside compile)."""
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def cube3d_min_rows() -> int:
    """Opt-in hybrid threshold: use Cube3D V1 for rows >= min_rows and fall back
    to hier3_zc for smaller T (default 0 = always Cube3D when armed).
    Set ERGO_FUSED_AR_CUBE3D_MIN_ROWS=256 to use hier3_zc at T=144 and unrolled
    Cube3D at T=256..768.
    """
    raw = os.environ.get("ERGO_FUSED_AR_CUBE3D_MIN_ROWS", "0").strip()
    try:
        return int(raw) if raw else 0
    except ValueError:
        return 0


def estimate_scoped_vmem_bytes(
    rows: int,
    hidden: int,
    *,
    fp8_dynamic: bool,
    has_shared: bool,
    r_tile: int = _ROW_TILE,
    use_cube3d: bool = False,
) -> int:
    """Exact scoped VMEM bytes including VMEM ``x_ref`` (matches TPU7x silicon)."""
    x_vmem = rows * hidden * 2
    frn_scratch = 2 * r_tile * hidden * (12 if has_shared else 10)
    if use_cube3d:
        use_v3_est = (
            small_ar.cube3d_ar_frn_v3_enabled()
            and small_ar.cube3d_16_v3_supported(
                rows, hidden, fp8_dynamic=fp8_dynamic
            )
        )
        if use_v3_est:
            use_x_hbm_v3 = small_ar.cube3d_16_v3_x_in_hbm(
                rows,
                hidden,
                extra_vmem_bytes=frn_scratch,
                scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
            )
            eff_frn_scratch = frn_scratch
            if (rows % 64 == 0) and (r_tile == _ROW_TILE):
                frn_32 = 2 * 32 * hidden * (12 if has_shared else 10)
                xh_32 = small_ar.cube3d_16_v3_x_in_hbm(
                    rows,
                    hidden,
                    extra_vmem_bytes=frn_32,
                    scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
                )
                v3_32 = (
                    (0 if xh_32 else x_vmem)
                    + rows * hidden * 2
                    + small_ar.cube3d_16_v3_scratch_vmem_bytes(rows, hidden)
                    + frn_32
                )
                same_xh = (xh_32 and use_x_hbm_v3) or (
                    (not xh_32) and (not use_x_hbm_v3)
                )
                if same_xh and (
                    v3_32 <= _FUSED_AR_FRN_SCOPED_BUDGET_BYTES
                ):
                    eff_frn_scratch = frn_32
            return (
                (0 if use_x_hbm_v3 else x_vmem)
                + rows * hidden * 2
                + small_ar.cube3d_16_v3_scratch_vmem_bytes(rows, hidden)
                + eff_frn_scratch
            )
        use_x_hbm_v1 = small_ar.cube3d_16_x_in_hbm(
            rows,
            hidden,
            fp8_dynamic=fp8_dynamic,
            extra_vmem_bytes=frn_scratch,
            scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
        )
        return (
            (0 if use_x_hbm_v1 else x_vmem)
            + rows * hidden * 2
            + small_ar.cube3d_16_scratch_vmem_bytes(
                rows, hidden, fp8_dynamic=fp8_dynamic
            )
            + frn_scratch
        )
    half = hidden // 2
    g = _PLANE_CHIPS
    p = (_NUM_CORES // 2) // g
    q = half // g
    own = hidden // _NUM_CORES
    if fp8_dynamic:
        q_dyn = q + LANES
        own_dyn = own + LANES
        s5_w = p * own_dyn
        ici_scratch = (
            rows * half * 2
            + 2 * g * rows * q_dyn
            + 3 * p * rows * own_dyn
            + (1 + g) * rows * s5_w
        )
    else:
        ici_scratch = (
            rows * half * 2
            + 2 * g * rows * q * 2
            + 3 * p * rows * own * 2
            + rows * q * 2
        )
    return x_vmem + rows * hidden * 2 + ici_scratch + frn_scratch


def estimate_vmem_bytes(
    rows: int,
    hidden: int,
    *,
    fp8_dynamic: bool,
    has_shared: bool,
    r_tile: int = _ROW_TILE,
    use_cube3d: bool = False,
) -> int:
    """Exact total VMEM footprint (bytes) of the fused 16-core kernel."""
    n_vecs = 5 if has_shared else 4
    vecs = n_vecs * hidden * 4
    return vecs + estimate_scoped_vmem_bytes(
        rows,
        hidden,
        fp8_dynamic=fp8_dynamic,
        has_shared=has_shared,
        r_tile=r_tile,
        use_cube3d=use_cube3d,
    )


def fits_vmem_budget(
    rows: int,
    hidden: int,
    *,
    fp8_dynamic: bool,
    has_shared: bool,
    use_cube3d: bool = False,
) -> bool:
    if (
        estimate_vmem_bytes(
            rows,
            hidden,
            fp8_dynamic=fp8_dynamic,
            has_shared=has_shared,
            use_cube3d=use_cube3d,
        )
        > _VMEM_BUDGET_BYTES
    ):
        return False
    if (
        estimate_scoped_vmem_bytes(
            rows,
            hidden,
            fp8_dynamic=fp8_dynamic,
            has_shared=has_shared,
            use_cube3d=use_cube3d,
        )
        > _FUSED_AR_FRN_SCOPED_BUDGET_BYTES
    ):
        return False
    return True


def _frn_v2_strip(
    branch_vmem: Any,
    strip_idx: Any,
    res_in_slot: Any,
    res_out_slot: Any,
    next_out_slot: Any,
    pw_ref: Any,
    bc_ref: Any,
    rc_ref: Any,
    nw_ref: Any,
    sh_in_slot: Any,
    ss_ref: Any,
    *,
    eps: float,
    has_shared: bool,
    hidden: int,
    r_tile: int,
    col_tile: int,
) -> None:
    """Bit-exact ``FRN_V2`` (``col_tile=512``, <= 26 live VREGs) on one strip."""
    branch_dtype = branch_vmem.dtype
    inv_h = jnp.float32(1.0 / hidden)
    r_sl = pl.ds(strip_idx * r_tile, r_tile)

    if has_shared:
        s_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = sh_in_slot[:, sc].astype(jnp.float32)
            part = jnp.sum(s_c * s_c, axis=-1, keepdims=True)
            s_ss = part if s_ss is None else (s_ss + part)
        s_rstd = lax.rsqrt(s_ss * inv_h + eps)

        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                (sh_in_slot[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc])
                .astype(branch_dtype)
                .astype(jnp.float32)
            )
            b_c = (branch_vmem[r_sl, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            # Reuse next_out_slot as scratch for summed branch (overwritten in pass 4).
            next_out_slot[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)
    else:
        b_ss = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = branch_vmem[r_sl, sc].astype(jnp.float32)
            part = jnp.sum(b_f * b_f, axis=-1, keepdims=True)
            b_ss = part if b_ss is None else (b_ss + part)

    b_rstd = lax.rsqrt(b_ss * inv_h + eps)

    res_ss = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        if has_shared:
            b_n = next_out_slot[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        else:
            b_n = branch_vmem[r_sl, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * res_in_slot[:, sc]
        res_out_slot[:, sc] = res_c
        part = jnp.sum(res_c * res_c, axis=-1, keepdims=True)
        res_ss = part if res_ss is None else (res_ss + part)

    next_rstd = lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        next_out_slot[:, sc] = (
            res_out_slot[:, sc] * next_rstd * nw_ref[:, sc]
        ).astype(next_out_slot.dtype)


def _frn_v2_strip_zs(
    branch_vmem: Any,
    strip_idx: Any,
    res_in_slot: Any,
    res_out_slot: Any,
    next_out_slot: Any,
    pw_ref: Any,
    bc_ref: Any,
    rc_ref: Any,
    nw_ref: Any,
    sh_in_slot: Any,
    ss_ref: Any,
    *,
    eps: float,
    has_shared: bool,
    hidden: int,
    r_tile: int,
    col_tile: int,
) -> None:
    """Zero-spill ``FRN_V2`` strip with 128-lane folded ``vred``.

    Identical tile geometry and VREG footprint (``col_tile=512``, ``maxV=8V``)
    to ``_frn_v2_strip``, but folds ``x * x`` elementwise across all
    ``hidden // 128`` lane-aligned 128-col chunks into a single
    ``(r_tile, 128)`` FP32 accumulator before executing **1** cross-lane
    ``jnp.sum(..., axis=-1, keepdims=True)`` per RMSNorm (``16x`` fewer XLU
    reductions per strip: ``32 -> 2`` for ``sh=0``, ``48 -> 3`` for ``sh=1``).
    """
    if col_tile % LANES != 0:
        _frn_v2_strip(
            branch_vmem,
            strip_idx,
            res_in_slot,
            res_out_slot,
            next_out_slot,
            pw_ref,
            bc_ref,
            rc_ref,
            nw_ref,
            sh_in_slot,
            ss_ref,
            eps=eps,
            has_shared=has_shared,
            hidden=hidden,
            r_tile=r_tile,
            col_tile=col_tile,
        )
        return

    branch_dtype = branch_vmem.dtype
    inv_h = jnp.float32(1.0 / hidden)
    r_sl = pl.ds(strip_idx * r_tile, r_tile)
    n_lane_blocks = col_tile // LANES

    def _fold_sq(sq: jax.Array, acc: jax.Array | None) -> jax.Array:
        if n_lane_blocks == 4:
            chunk = (sq[:, 0:128] + sq[:, 128:256]) + (
                sq[:, 256:384] + sq[:, 384:512]
            )
        else:
            chunk = sq[:, 0:LANES]
            for lb in range(1, n_lane_blocks):
                chunk = chunk + sq[:, lb * LANES : (lb + 1) * LANES]
        return chunk if acc is None else (acc + chunk)

    if has_shared:
        s_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = sh_in_slot[:, sc].astype(jnp.float32)
            s_ss_128 = _fold_sq(s_c * s_c, s_ss_128)
        s_ss = jnp.sum(s_ss_128, axis=-1, keepdims=True)
        s_rstd = lax.rsqrt(s_ss * inv_h + eps)

        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            s_c = (
                (sh_in_slot[:, sc].astype(jnp.float32) * s_rstd * ss_ref[:, sc])
                .astype(branch_dtype)
                .astype(jnp.float32)
            )
            b_c = (branch_vmem[r_sl, sc].astype(jnp.float32) + s_c).astype(branch_dtype)
            # Reuse next_out_slot as scratch for summed branch (overwritten in pass 4).
            next_out_slot[:, sc] = b_c
            b_f = b_c.astype(jnp.float32)
            b_ss_128 = _fold_sq(b_f * b_f, b_ss_128)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)
    else:
        b_ss_128 = None
        for c0 in range(0, hidden, col_tile):
            sc = pl.ds(c0, col_tile)
            b_f = branch_vmem[r_sl, sc].astype(jnp.float32)
            b_ss_128 = _fold_sq(b_f * b_f, b_ss_128)
        b_ss = jnp.sum(b_ss_128, axis=-1, keepdims=True)

    b_rstd = lax.rsqrt(b_ss * inv_h + eps)

    res_ss_128 = None
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        if has_shared:
            b_n = next_out_slot[:, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        else:
            b_n = branch_vmem[r_sl, sc].astype(jnp.float32) * b_rstd * pw_ref[:, sc]
        res_c = bc_ref[:, sc] * b_n + rc_ref[:, sc] * res_in_slot[:, sc]
        res_out_slot[:, sc] = res_c
        res_ss_128 = _fold_sq(res_c * res_c, res_ss_128)
    res_ss = jnp.sum(res_ss_128, axis=-1, keepdims=True)

    next_rstd = lax.rsqrt(res_ss * inv_h + eps)
    for c0 in range(0, hidden, col_tile):
        sc = pl.ds(c0, col_tile)
        next_out_slot[:, sc] = (
            res_out_slot[:, sc] * next_rstd * nw_ref[:, sc]
        ).astype(next_out_slot.dtype)


def fused_ar_residual_norm_jax(
    x: jax.Array,
    rank: jax.Array | None,
    residual: jax.Array,
    pw: jax.Array,
    bc: jax.Array,
    rc: jax.Array,
    nw: jax.Array,
    shared: jax.Array | None = None,
    ss: jax.Array | None = None,
    *,
    axis: str,
    eps: float,
    fp8_dynamic: bool = False,
    use_cube3d: bool = False,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    collective_id: int = small_ar.CUBE3D_COLLECTIVE_ID,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """16-core ``hier_3stage_zc[_fp8_dyn]`` (or ``cube3d``) fused with ``FRN_V2``.

    Must be called inside ``jax.shard_map(..., mesh=mesh)`` over ``axis`` with
    ``num_cores == 16``, ``rows >= 16``, ``rows % 16 == 0``, ``hidden % 2048 == 0``,
    ``x.dtype == jnp.bfloat16``, and ``residual.dtype == jnp.float32``.
    """
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    has_shared = shared is not None
    if rows < _ROW_TILE or rows % _ROW_TILE != 0:
        raise ValueError(f"rows={rows} must be a positive multiple of {_ROW_TILE}")
    if hidden % (_NUM_CORES * LANES) != 0:
        raise ValueError(
            f"hidden={hidden} must be a multiple of {_NUM_CORES * LANES}"
        )
    if jnp.dtype(x.dtype) != jnp.bfloat16:
        raise ValueError(f"Expected bf16 x, got {x.dtype}")
    eff_cube3d = bool(
        use_cube3d
        and rows >= cube3d_min_rows()
        and small_ar.can_use_cube3d_16(
            rows,
            hidden,
            num_cores=_NUM_CORES,
            use_fp8_wire=fp8_dynamic,
            fp8_dynamic=fp8_dynamic,
        )
        and fits_vmem_budget(
            rows,
            hidden,
            fp8_dynamic=fp8_dynamic,
            has_shared=has_shared,
            use_cube3d=True,
        )
    )
    if not eff_cube3d and not fits_vmem_budget(
        rows,
        hidden,
        fp8_dynamic=fp8_dynamic,
        has_shared=has_shared,
        use_cube3d=False,
    ):
        raise ValueError(
            f"Fused AR+FRN VMEM overflow for rows={rows}, hidden={hidden}, "
            f"fp8_dynamic={fp8_dynamic}, has_shared={has_shared}, "
            f"use_cube3d={eff_cube3d}"
        )

    if eff_cube3d:
        return _fused_cube3d_ar_residual_norm_jax(
            x,
            rank,
            residual,
            pw,
            bc,
            rc,
            nw,
            shared=shared,
            ss=ss,
            axis=axis,
            eps=eps,
            fp8_dynamic=fp8_dynamic,
            mesh_to_phys_chip=mesh_to_phys_chip,
            collective_id=(
                small_ar.CUBE3D_COLLECTIVE_ID
                if collective_id == small_ar.COLLECTIVE_ID
                else collective_id
            ),
            interpret=interpret,
        )

    G = _PLANE_CHIPS
    P = (_NUM_CORES // 2) // G
    log2g = G.bit_length() - 1
    half = hidden // 2
    q = half // G
    own = hidden // _NUM_CORES
    dict_ids = rank is not None
    r_tile = _ROW_TILE
    col_tile = _COL_TILE if (hidden % _COL_TILE == 0) else hidden
    n_strips = rows // r_tile
    n_pairs = n_strips // 2
    has_tail = (n_strips % 2) == 1
    xor_masks = (
        (1,)
        + tuple(k << 1 for k in range(1, G))
        + tuple(k << (log2g + 1) for k in range(1, P))
    )

    if fp8_dynamic:
        from vllm_torchtpu.kernels import fp8_wire

        q_dyn = q + LANES
        own_dyn = own + LANES
        s5_w = P * own_dyn
        r_blk = math.gcd(rows, 32)
        n_rblks = rows // r_blk
    else:
        fp8_wire = None
        q_dyn = own_dyn = s5_w = r_blk = n_rblks = 0

    def core_of(plane, gp, subcore):
        return (((plane << jnp.int32(log2g)) | gp) << jnp.int32(1)) | subcore

    def kernel(*refs):
        me, rest = split_rank(refs, dict_ids, axis)
        idx = 0
        x_ref = rest[idx]; idx += 1
        res_hbm = rest[idx]; idx += 1
        if has_shared:
            sh_hbm = rest[idx]; idx += 1
            ss_ref = rest[idx]; idx += 1
        else:
            sh_hbm = ss_ref = None
        pw_ref = rest[idx]; idx += 1
        bc_ref = rest[idx]; idx += 1
        rc_ref = rest[idx]; idx += 1
        nw_ref = rest[idx]; idx += 1
        res_out_hbm = rest[idx]; idx += 1
        next_out_hbm = rest[idx]; idx += 1

        # Scratch: branch_vmem + ICI buffers + 12 ICI sems + FRN double buffers + FRN sems.
        branch_vmem = rest[idx]; idx += 1
        if fp8_dynamic:
            s1_recv = rest[idx]; idx += 1
            s2_mine = rest[idx]; idx += 1
            s2_slices = rest[idx]; idx += 1
            s3_mine = rest[idx]; idx += 1
            s3_slices = rest[idx]; idx += 1
            s4_gathered = rest[idx]; idx += 1
            s5_send = rest[idx]; idx += 1
            s5_slices = rest[idx]; idx += 1
        else:
            s1_recv = rest[idx]; idx += 1
            s2_mine = rest[idx]; idx += 1
            s2_slices = rest[idx]; idx += 1
            s3_mine = rest[idx]; idx += 1
            s3_slices = rest[idx]; idx += 1
            s4_gathered = rest[idx]; idx += 1
            s5_send = rest[idx]; idx += 1
            s5_slices = None
        (
            send1, recv1,
            send2, recv2,
            send3, recv3,
            send4, recv4,
            send5, recv5,
            send6, recv6,
        ) = rest[idx : idx + 12]
        idx += 12

        res_in_buf = rest[idx]; idx += 1
        res_out_buf = rest[idx]; idx += 1
        next_out_buf = rest[idx]; idx += 1
        if has_shared:
            sh_in_buf = rest[idx]; idx += 1
        else:
            sh_in_buf = None
        sem_rin0, sem_rin1 = rest[idx], rest[idx + 1]; idx += 2
        sem_rout0, sem_rout1 = rest[idx], rest[idx + 1]; idx += 2
        sem_nout0, sem_nout1 = rest[idx], rest[idx + 1]; idx += 2
        if has_shared:
            sem_sin0, sem_sin1 = rest[idx], rest[idx + 1]; idx += 2
        else:
            sem_sin0 = sem_sin1 = None

        def _load_copy(strip_i, slot):
            r_sl = pl.ds(strip_i * r_tile, r_tile)
            sem_r = sem_rin0 if slot == 0 else sem_rin1
            c_r = pltpu.make_async_copy(res_hbm.at[r_sl], res_in_buf.at[slot], sem_r)
            if has_shared:
                sem_s = sem_sin0 if slot == 0 else sem_sin1
                c_s = pltpu.make_async_copy(sh_hbm.at[r_sl], sh_in_buf.at[slot], sem_s)
                return c_r, c_s
            return c_r, None

        def _start_load(strip_i, slot):
            c_r, c_s = _load_copy(strip_i, slot)
            c_r.start()
            if c_s is not None:
                c_s.start()

        def _wait_load(strip_i, slot):
            c_r, c_s = _load_copy(strip_i, slot)
            c_r.wait()
            if c_s is not None:
                c_s.wait()

        def _store_copy(strip_i, slot):
            r_sl = pl.ds(strip_i * r_tile, r_tile)
            sem_ro = sem_rout0 if slot == 0 else sem_rout1
            sem_no = sem_nout0 if slot == 0 else sem_nout1
            c_ro = pltpu.make_async_copy(res_out_buf.at[slot], res_out_hbm.at[r_sl], sem_ro)
            c_no = pltpu.make_async_copy(next_out_buf.at[slot], next_out_hbm.at[r_sl], sem_no)
            return c_ro, c_no

        def _start_store(strip_i, slot):
            c_ro, c_no = _store_copy(strip_i, slot)
            c_ro.start()
            c_no.start()

        def _wait_store(strip_i, slot):
            c_ro, c_no = _store_copy(strip_i, slot)
            c_ro.wait()
            c_no.wait()

        # --- Phase 1: 16-core hier_3stage_zc (with strip-0 HBM prefetch overlapped!) ---
        barrier_peers(me, xor_masks, axis, dict_ids)

        # Prefetch strip 0 of residual (+ shared) from HBM behind Steps 1-6 ICI!
        _start_load(jnp.int32(0), 0)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)
        plane = chip >> jnp.int32(log2g)
        gp = chip & jnp.int32(G - 1)

        # Step 1: zero-copy intra-chip BF16 RS from x_ref -> s1_recv.
        @pl.when(subcore == 0)
        def _():
            push(
                x_ref.at[:, pl.ds(half, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            push(
                x_ref.at[:, pl.ds(0, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv1)

        if fp8_dynamic:
            assert fp8_wire is not None and s5_slices is not None

            @pl.when(subcore == 0)
            def _():
                for c in range(G):
                    col_sl = pl.ds(c * q, q)

                    def _s1_b0(ri, _, c=c, col_sl=col_sl):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = (
                            x_ref[r_sl, col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, col_sl].astype(jnp.float32)
                        )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s2_mine[c, r_sl, pl.ds(0, q)] = q_u8
                        s2_mine[c, r_sl, pl.ds(q, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s1_b0, None)

            @pl.when(subcore == 1)
            def _():
                for c in range(G):
                    x_col_sl = pl.ds(half + c * q, q)
                    r_col_sl = pl.ds(c * q, q)

                    def _s1_b1(ri, _, c=c, x_col_sl=x_col_sl, r_col_sl=r_col_sl):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = (
                            x_ref[r_sl, x_col_sl].astype(jnp.float32)
                            + s1_recv[r_sl, r_col_sl].astype(jnp.float32)
                        )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s2_mine[c, r_sl, pl.ds(0, q)] = q_u8
                        s2_mine[c, r_sl, pl.ds(q, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s1_b1, None)

            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s2_mine.at[c],
                        s2_slices.at[gp],
                        send2,
                        recv2,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)

            for p in range(P):
                col_sl = pl.ds(p * own, own)

                def _s2_b(ri, _, p=p, col_sl=col_sl):
                    r_sl = pl.ds(ri * r_blk, r_blk)
                    acc = fp8_wire.e8m0_dequantize_rows(
                        s2_slices[0, r_sl, col_sl],
                        s2_slices[0, r_sl, pl.ds(q, LANES)],
                        out_dtype=jnp.float32,
                    )
                    for g in range(1, G):
                        acc = acc + fp8_wire.e8m0_dequantize_rows(
                            s2_slices[g, r_sl, col_sl],
                            s2_slices[g, r_sl, pl.ds(q, LANES)],
                            out_dtype=jnp.float32,
                        )
                    q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                    s3_mine[p, r_sl, pl.ds(0, own)] = q_u8
                    s3_mine[p, r_sl, pl.ds(own, LANES)] = e_u8

                lax.fori_loop(0, n_rblks, _s2_b, None)

            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s3_mine.at[p],
                        s3_slices.at[plane],
                        send3,
                        recv3,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)

            for pl_id in range(P):

                @pl.when(plane == pl_id)
                def _(pl_id=pl_id):
                    def _s3_b(ri, _, pl_id=pl_id):
                        r_sl = pl.ds(ri * r_blk, r_blk)
                        acc = fp8_wire.e8m0_dequantize_rows(
                            s3_slices[0, r_sl, pl.ds(0, own)],
                            s3_slices[0, r_sl, pl.ds(own, LANES)],
                            out_dtype=jnp.float32,
                        )
                        for p in range(1, P):
                            acc = acc + fp8_wire.e8m0_dequantize_rows(
                                s3_slices[p, r_sl, pl.ds(0, own)],
                                s3_slices[p, r_sl, pl.ds(own, LANES)],
                                out_dtype=jnp.float32,
                            )
                        q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(acc, lane_align=LANES)
                        s4_gathered[pl_id, r_sl, pl.ds(0, own)] = q_u8
                        s4_gathered[pl_id, r_sl, pl.ds(own, LANES)] = e_u8

                    lax.fori_loop(0, n_rblks, _s3_b, None)

            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s4_gathered.at[plane],
                        s4_gathered.at[plane],
                        send4,
                        recv4,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
            for p in range(P):
                s5_send[:, pl.ds(p * own_dyn, own_dyn)] = s4_gathered[p]

            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s5_send,
                        s5_slices.at[gp],
                        send5,
                        recv5,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s5_slices[pl.ds(gp, 1)] = s5_send[...][None]
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], recv5)

            @pl.when(subcore == 0)
            def _():
                for g in range(G):
                    for p in range(P):
                        col_sl = pl.ds(g * q + p * own, own)
                        src_q_sl = pl.ds(p * own_dyn, own)
                        src_e_sl = pl.ds(p * own_dyn + own, LANES)

                        def _s5_b0(
                            ri,
                            _,
                            g=g,
                            col_sl=col_sl,
                            src_q_sl=src_q_sl,
                            src_e_sl=src_e_sl,
                        ):
                            r_sl = pl.ds(ri * r_blk, r_blk)
                            branch_vmem[r_sl, col_sl] = fp8_wire.e8m0_dequantize_rows(
                                s5_slices[g, r_sl, src_q_sl],
                                s5_slices[g, r_sl, src_e_sl],
                                out_dtype=x.dtype,
                            )

                        lax.fori_loop(0, n_rblks, _s5_b0, None)

            @pl.when(subcore == 1)
            def _():
                for g in range(G):
                    for p in range(P):
                        col_sl = pl.ds(half + g * q + p * own, own)
                        src_q_sl = pl.ds(p * own_dyn, own)
                        src_e_sl = pl.ds(p * own_dyn + own, LANES)

                        def _s5_b1(
                            ri,
                            _,
                            g=g,
                            col_sl=col_sl,
                            src_q_sl=src_q_sl,
                            src_e_sl=src_e_sl,
                        ):
                            r_sl = pl.ds(ri * r_blk, r_blk)
                            branch_vmem[r_sl, col_sl] = fp8_wire.e8m0_dequantize_rows(
                                s5_slices[g, r_sl, src_q_sl],
                                s5_slices[g, r_sl, src_e_sl],
                                out_dtype=x.dtype,
                            )

                        lax.fori_loop(0, n_rblks, _s5_b1, None)
        else:
            # Pure BF16 zero-copy hier_3stage_zc (bit-exact with all_reduce.py).
            @pl.when(subcore == 0)
            def _():
                for c in range(G):
                    col_sl = pl.ds(c * q, q)
                    s2_mine[c] = (
                        x_ref[:, col_sl].astype(jnp.float32)
                        + s1_recv[:, col_sl].astype(jnp.float32)
                    ).astype(x_ref.dtype)

            @pl.when(subcore == 1)
            def _():
                for c in range(G):
                    s2_mine[c] = (
                        x_ref[:, pl.ds(half + c * q, q)].astype(jnp.float32)
                        + s1_recv[:, pl.ds(c * q, q)].astype(jnp.float32)
                    ).astype(x_ref.dtype)

            for c in range(G):

                @pl.when(jnp.int32(c) != gp)
                def _(c=c):
                    push(
                        s2_mine.at[c],
                        s2_slices.at[gp],
                        send2,
                        recv2,
                        core_of(plane, jnp.int32(c), subcore),
                        axis,
                        dict_ids,
                    )

            s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)

            for p in range(P):
                col_sl = pl.ds(p * own, own)
                acc = s2_slices[0, :, col_sl].astype(jnp.float32)
                for g in range(1, G):
                    acc = acc + s2_slices[g, :, col_sl].astype(jnp.float32)
                s3_mine[p] = acc.astype(x_ref.dtype)

            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s3_mine.at[p],
                        s3_slices.at[plane],
                        send3,
                        recv3,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
            wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)

            acc3 = s3_slices[0].astype(jnp.float32)
            for p in range(1, P):
                acc3 = acc3 + s3_slices[p].astype(jnp.float32)
            s4_gathered[pl.ds(plane, 1)] = acc3.astype(x_ref.dtype)[None]

            for p in range(P):

                @pl.when(jnp.int32(p) != plane)
                def _(p=p):
                    push(
                        s4_gathered.at[plane],
                        s4_gathered.at[plane],
                        send4,
                        recv4,
                        core_of(jnp.int32(p), gp, subcore),
                        axis,
                        dict_ids,
                    )

            wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
            for p in range(P):
                s5_send[:, pl.ds(p * own, own)] = s4_gathered[p]

            @pl.when(subcore == 0)
            def _():
                for g in range(G):

                    @pl.when(gp == g)
                    def _(g=g):
                        col_sl = pl.ds(g * q, q)
                        for c in range(G):
                            if c != g:
                                push(
                                    s5_send,
                                    branch_vmem.at[:, col_sl],
                                    send5,
                                    recv5,
                                    core_of(plane, jnp.int32(c), subcore),
                                    axis,
                                    dict_ids,
                                )
                        branch_vmem[:, col_sl] = s5_send[...]

            @pl.when(subcore == 1)
            def _():
                for g in range(G):

                    @pl.when(gp == g)
                    def _(g=g):
                        col_sl = pl.ds(half + g * q, q)
                        for c in range(G):
                            if c != g:
                                push(
                                    s5_send,
                                    branch_vmem.at[:, col_sl],
                                    send5,
                                    recv5,
                                    core_of(plane, jnp.int32(c), subcore),
                                    axis,
                                    dict_ids,
                                )
                        branch_vmem[:, col_sl] = s5_send[...]

            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv5)

        # Step 6: zero-copy intra-chip BF16 AG directly between disjoint halves of branch_vmem.
        @pl.when(subcore == 0)
        def _():
            push(
                branch_vmem.at[:, pl.ds(0, half)],
                branch_vmem.at[:, pl.ds(0, half)],
                send6,
                recv6,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            push(
                branch_vmem.at[:, pl.ds(half, half)],
                branch_vmem.at[:, pl.ds(half, half)],
                send6,
                recv6,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv6)

        # --- Phase 2: Double-buffered FRN_V2 directly on read-only branch_vmem ---
        def _pair_body(p_idx, _):
            s0 = jnp.int32(2) * p_idx
            s1 = s0 + jnp.int32(1)
            # Prefetch odd strip s1 into slot 1 while computing even strip s0.
            _start_load(s1, 1)
            _wait_load(s0, 0)

            @pl.when(p_idx > 0)
            def _():
                _wait_store(s0 - jnp.int32(2), 0)

            _frn_v2_strip(
                branch_vmem,
                s0,
                res_in_buf.at[0],
                res_out_buf.at[0],
                next_out_buf.at[0],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[0] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s0, 0)

            # Prefetch next even strip s1 + 1 into slot 0 while computing odd strip s1.
            @pl.when(s1 + jnp.int32(1) < jnp.int32(n_strips))
            def _():
                _start_load(s1 + jnp.int32(1), 0)

            _wait_load(s1, 1)

            @pl.when(p_idx > 0)
            def _():
                _wait_store(s1 - jnp.int32(2), 1)

            _frn_v2_strip(
                branch_vmem,
                s1,
                res_in_buf.at[1],
                res_out_buf.at[1],
                next_out_buf.at[1],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[1] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s1, 1)
            return None

        if n_pairs > 0:
            lax.fori_loop(0, n_pairs, _pair_body, None)

        if has_tail:
            s_last = jnp.int32(2 * n_pairs)
            _wait_load(s_last, 0)
            if n_pairs > 0:
                _wait_store(s_last - jnp.int32(2), 0)
            _frn_v2_strip(
                branch_vmem,
                s_last,
                res_in_buf.at[0],
                res_out_buf.at[0],
                next_out_buf.at[0],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[0] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s_last, 0)
            _wait_store(s_last, 0)
        else:
            _wait_store(jnp.int32(2 * n_pairs - 2), 0)

        if n_pairs > 0:
            _wait_store(jnp.int32(2 * n_pairs - 1), 1)

        # Drain ICI send semaphores (overlapped behind FRN_V2; branch_vmem is read-only).
        wait_bytes_of(s1_recv, send1)
        wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
        wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
        wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
        if fp8_dynamic:
            assert s5_slices is not None
            wait_bytes_of(s5_slices.at[pl.ds(0, G - 1)], send5)
        else:
            wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send5)
        wait_bytes_of(s1_recv, send6)

    def _vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if dict_ids else []
    args: list[jax.Array] = ([] if not dict_ids else [rank.astype(jnp.int32)]) + [
        x,
        residual.astype(jnp.float32),
    ]
    in_specs: list[Any] = [
        *rank_specs,
        pl.BlockSpec(),  # x in VMEM
        pl.BlockSpec(memory_space=pltpu.HBM),  # residual in HBM
    ]
    if has_shared:
        assert shared is not None and ss is not None
        args += [shared.astype(x.dtype), _vec(ss)]
        in_specs += [
            pl.BlockSpec(memory_space=pltpu.HBM),  # shared in HBM
            pl.BlockSpec(),  # ss in VMEM (1, H)
        ]
    args += [_vec(pw), _vec(bc), _vec(rc), _vec(nw)]
    in_specs += [pl.BlockSpec()] * 4

    scratch: list[Any] = [pltpu.VMEM((rows, hidden), x.dtype)]  # branch_vmem
    if fp8_dynamic:
        scratch += [
            pltpu.VMEM((rows, half), x.dtype),  # s1_recv
            pltpu.VMEM((G, rows, q_dyn), jnp.uint8),  # s2_mine
            pltpu.VMEM((G, rows, q_dyn), jnp.uint8),  # s2_slices
            pltpu.VMEM((P, rows, own_dyn), jnp.uint8),  # s3_mine
            pltpu.VMEM((P, rows, own_dyn), jnp.uint8),  # s3_slices
            pltpu.VMEM((P, rows, own_dyn), jnp.uint8),  # s4_gathered
            pltpu.VMEM((rows, s5_w), jnp.uint8),  # s5_send
            pltpu.VMEM((G, rows, s5_w), jnp.uint8),  # s5_slices
        ]
    else:
        scratch += [
            pltpu.VMEM((rows, half), x.dtype),  # s1_recv
            pltpu.VMEM((G, rows, q), x.dtype),  # s2_mine
            pltpu.VMEM((G, rows, q), x.dtype),  # s2_slices
            pltpu.VMEM((P, rows, own), x.dtype),  # s3_mine
            pltpu.VMEM((P, rows, own), x.dtype),  # s3_slices
            pltpu.VMEM((P, rows, own), x.dtype),  # s4_gathered
            pltpu.VMEM((rows, q), x.dtype),  # s5_send
        ]
    scratch += [pltpu.SemaphoreType.DMA] * 12  # send1..6, recv1..6
    scratch += [
        pltpu.VMEM((2, r_tile, hidden), jnp.float32),  # res_in_buf
        pltpu.VMEM((2, r_tile, hidden), jnp.float32),  # res_out_buf
        pltpu.VMEM((2, r_tile, hidden), x.dtype),  # next_out_buf
    ]
    if has_shared:
        scratch.append(pltpu.VMEM((2, r_tile, hidden), x.dtype))  # sh_in_buf
    scratch += [pltpu.SemaphoreType.DMA] * (8 if has_shared else 6)

    tag = "fp8_dyn" if fp8_dynamic else "bf16"
    sh_tag = "_shared" if has_shared else ""
    out_specs = (
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    out_shapes = (
        jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
        jax.ShapeDtypeStruct((rows, hidden), x.dtype),
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid=(),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_FUSED_AR_FRN_VMEM_LIMIT_BYTES,
            **({"disable_bounds_checks": True} if _no_bounds_checks() else {}),
        ),
        interpret=interpret,
        name=f"ergo_fused_ar_frn_{tag}{sh_tag}_n16_r{rows}",
    )(*args)


def _fused_cube3d_ar_residual_norm_jax(
    x: jax.Array,
    rank: jax.Array | None,
    residual: jax.Array,
    pw: jax.Array,
    bc: jax.Array,
    rc: jax.Array,
    nw: jax.Array,
    shared: jax.Array | None = None,
    ss: jax.Array | None = None,
    *,
    axis: str,
    eps: float,
    fp8_dynamic: bool = False,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    collective_id: int = small_ar.CUBE3D_COLLECTIVE_ID,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """16-core Cube3D AR (V1 / V3) fused with double-buffered ``FRN_V2``."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
        normalize_mesh_to_phys_chip,
    )

    rows, hidden = int(x.shape[0]), int(x.shape[1])
    has_shared = shared is not None
    dict_ids = rank is not None
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, 8)
    use_v3 = (
        small_ar.cube3d_ar_frn_v3_enabled()
        and small_ar.cube3d_16_v3_supported(
            rows, hidden, fp8_dynamic=fp8_dynamic
        )
    )
    r_tile = _ROW_TILE
    col_tile = _COL_TILE if (hidden % _COL_TILE == 0) else hidden
    if use_v3:
        rows_pad = rows
        use_u16 = False
        frn_scratch_16 = 2 * _ROW_TILE * hidden * (12 if has_shared else 10)
        x_hbm_16 = small_ar.cube3d_16_v3_x_in_hbm(
            rows,
            hidden,
            extra_vmem_bytes=frn_scratch_16,
            scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
        )
        x_in_hbm = x_hbm_16
        # Upgrade FRN strip tile to r_tile=32 (col_tile=256 -> 8V peak, 2x larger
        # HBM bursts, 1:1 with 64-row Step-7 chunks) whenever it fits <= 40 MiB
        # without forcing x_in_hbm on buckets that otherwise stay VMEM-resident.
        if rows % 64 == 0:
            frn_scratch_32 = 2 * 32 * hidden * (12 if has_shared else 10)
            x_hbm_32 = small_ar.cube3d_16_v3_x_in_hbm(
                rows,
                hidden,
                extra_vmem_bytes=frn_scratch_32,
                scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
            )
            v3_scoped_32 = (
                (0 if x_hbm_32 else rows * hidden * 2)
                + rows * hidden * 2
                + small_ar.cube3d_16_v3_scratch_vmem_bytes(rows, hidden)
                + frn_scratch_32
            )
            same_xh = (x_hbm_32 and x_hbm_16) or (
                (not x_hbm_32) and (not x_hbm_16)
            )
            if same_xh and (
                v3_scoped_32 <= _FUSED_AR_FRN_SCOPED_BUDGET_BYTES
            ):
                r_tile = 32
                col_tile = 256 if (hidden % 256 == 0) else hidden
        cube_scratch = small_ar.cube3d_16_v3_scratch_shapes(
            rows, hidden, x.dtype, x_in_hbm=x_in_hbm
        )
    else:
        rows_pad = rows
        use_u16 = small_ar.cube3d_v1_uses_u16(rows)
        frn_scratch_v1 = 2 * r_tile * hidden * (12 if has_shared else 10)
        x_in_hbm = small_ar.cube3d_16_x_in_hbm(
            rows,
            hidden,
            fp8_dynamic=fp8_dynamic,
            extra_vmem_bytes=frn_scratch_v1,
            scoped_budget=_FUSED_AR_FRN_SCOPED_BUDGET_BYTES,
        )
        cube_scratch = small_ar.cube3d_16_scratch_shapes(
            rows, hidden, x.dtype, fp8_dynamic=fp8_dynamic, x_in_hbm=x_in_hbm
        )
    n_strips = rows // r_tile
    n_pairs = n_strips // 2
    has_tail = (n_strips % 2) == 1
    n_cube_scratch = len(cube_scratch)
    zero_spill = use_v3 or small_ar.cube3d_zero_spill_enabled()
    strip_fn = _frn_v2_strip_zs if zero_spill else _frn_v2_strip

    def kernel(*refs):
        me, rest = split_rank(refs, dict_ids, axis)
        idx = 0
        x_ref = rest[idx]; idx += 1
        res_hbm = rest[idx]; idx += 1
        if has_shared:
            sh_hbm = rest[idx]; idx += 1
            ss_ref = rest[idx]; idx += 1
        else:
            sh_hbm = ss_ref = None
        pw_ref = rest[idx]; idx += 1
        bc_ref = rest[idx]; idx += 1
        rc_ref = rest[idx]; idx += 1
        nw_ref = rest[idx]; idx += 1
        res_out_hbm = rest[idx]; idx += 1
        next_out_hbm = rest[idx]; idx += 1

        branch_vmem = rest[idx]; idx += 1
        cube_refs = list(rest[idx : idx + n_cube_scratch]); idx += n_cube_scratch

        res_in_buf = rest[idx]; idx += 1
        res_out_buf = rest[idx]; idx += 1
        next_out_buf = rest[idx]; idx += 1
        if has_shared:
            sh_in_buf = rest[idx]; idx += 1
        else:
            sh_in_buf = None
        sem_rin0, sem_rin1 = rest[idx], rest[idx + 1]; idx += 2
        sem_rout0, sem_rout1 = rest[idx], rest[idx + 1]; idx += 2
        sem_nout0, sem_nout1 = rest[idx], rest[idx + 1]; idx += 2
        if has_shared:
            sem_sin0, sem_sin1 = rest[idx], rest[idx + 1]; idx += 2
        else:
            sem_sin0 = sem_sin1 = None

        def _load_copy(strip_i, slot):
            r_sl = pl.ds(strip_i * r_tile, r_tile)
            sem_r = sem_rin0 if slot == 0 else sem_rin1
            c_r = pltpu.make_async_copy(res_hbm.at[r_sl], res_in_buf.at[slot], sem_r)
            if has_shared:
                sem_s = sem_sin0 if slot == 0 else sem_sin1
                c_s = pltpu.make_async_copy(sh_hbm.at[r_sl], sh_in_buf.at[slot], sem_s)
                return c_r, c_s
            return c_r, None

        def _start_load(strip_i, slot):
            c_r, c_s = _load_copy(strip_i, slot)
            c_r.start()
            if c_s is not None:
                c_s.start()

        def _wait_load(strip_i, slot):
            c_r, c_s = _load_copy(strip_i, slot)
            c_r.wait()
            if c_s is not None:
                c_s.wait()

        def _store_copy(strip_i, slot):
            r_sl = pl.ds(strip_i * r_tile, r_tile)
            sem_ro = sem_rout0 if slot == 0 else sem_rout1
            sem_no = sem_nout0 if slot == 0 else sem_nout1
            c_ro = pltpu.make_async_copy(res_out_buf.at[slot], res_out_hbm.at[r_sl], sem_ro)
            c_no = pltpu.make_async_copy(next_out_buf.at[slot], next_out_hbm.at[r_sl], sem_no)
            return c_ro, c_no

        def _start_store(strip_i, slot):
            c_ro, c_no = _store_copy(strip_i, slot)
            c_ro.start()
            c_no.start()

        def _wait_store(strip_i, slot):
            c_ro, c_no = _store_copy(strip_i, slot)
            c_ro.wait()
            c_no.wait()

        # Phase 1: 3-strip cyclic 1-hop Cube3D AR into branch_vmem,
        # overlapping strip-0 HBM prefetch behind ICI!
        wait_s7_chunk = None
        if use_v3:
            deferred_sends, wait_s7_chunk = small_ar.cube3d_16_run_phase1_v3(
                me,
                x_ref,
                branch_vmem,
                cube_refs,
                axis=axis,
                dict_ids=dict_ids,
                m2p=m2p,
                on_after_barrier=lambda: _start_load(jnp.int32(0), 0),
                defer_send_waits=True,
                x_in_hbm=x_in_hbm,
                return_s7_waiter=True,
            )
        else:
            deferred_sends = small_ar.cube3d_16_run_phase1(
                me,
                x_ref,
                branch_vmem,
                cube_refs,
                axis=axis,
                dict_ids=dict_ids,
                m2p=m2p,
                fp8_dynamic=fp8_dynamic,
                on_after_barrier=lambda: _start_load(jnp.int32(0), 0),
                defer_send_waits=True,
                x_in_hbm=x_in_hbm,
            )

        # Phase 2: Double-buffered FRN_V2 directly on read-only branch_vmem.
        def _pair_body(p_idx, _):
            s0 = jnp.int32(2) * p_idx
            s1 = s0 + jnp.int32(1)
            _start_load(s1, 1)
            _wait_load(s0, 0)
            if wait_s7_chunk is not None:
                if r_tile == 32:
                    wait_s7_chunk(p_idx)
                else:
                    @pl.when((p_idx & jnp.int32(1)) == 0)
                    def _w_s7():
                        wait_s7_chunk(p_idx >> jnp.int32(1))

            @pl.when(p_idx > 0)
            def _():
                _wait_store(s0 - jnp.int32(2), 0)

            strip_fn(
                branch_vmem,
                s0,
                res_in_buf.at[0],
                res_out_buf.at[0],
                next_out_buf.at[0],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[0] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s0, 0)

            @pl.when(s1 + jnp.int32(1) < jnp.int32(n_strips))
            def _():
                _start_load(s1 + jnp.int32(1), 0)

            _wait_load(s1, 1)

            @pl.when(p_idx > 0)
            def _():
                _wait_store(s1 - jnp.int32(2), 1)

            strip_fn(
                branch_vmem,
                s1,
                res_in_buf.at[1],
                res_out_buf.at[1],
                next_out_buf.at[1],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[1] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s1, 1)
            return None

        if n_pairs > 0:
            lax.fori_loop(0, n_pairs, _pair_body, None)

        if has_tail:
            s_last = jnp.int32(2 * n_pairs)
            _wait_load(s_last, 0)
            if n_pairs > 0:
                _wait_store(s_last - jnp.int32(2), 0)
            strip_fn(
                branch_vmem,
                s_last,
                res_in_buf.at[0],
                res_out_buf.at[0],
                next_out_buf.at[0],
                pw_ref,
                bc_ref,
                rc_ref,
                nw_ref,
                sh_in_buf.at[0] if has_shared else None,
                ss_ref,
                eps=eps,
                has_shared=has_shared,
                hidden=hidden,
                r_tile=r_tile,
                col_tile=col_tile,
            )
            _start_store(s_last, 0)
            _wait_store(s_last, 0)
        else:
            _wait_store(jnp.int32(2 * n_pairs - 2), 0)

        if n_pairs > 0:
            _wait_store(jnp.int32(2 * n_pairs - 1), 1)

        # Drain Cube3D ICI send semaphores (overlapped behind FRN_V2!).
        for cp in deferred_sends:
            cp.wait_send()

    def _vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    rank_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] if dict_ids else []
    args: list[jax.Array] = ([] if not dict_ids else [rank.astype(jnp.int32)]) + [
        x,
        residual.astype(jnp.float32),
    ]
    in_specs: list[Any] = [
        *rank_specs,
        pl.BlockSpec(memory_space=pltpu.HBM) if x_in_hbm else pl.BlockSpec(),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    if has_shared:
        assert shared is not None and ss is not None
        args += [shared.astype(x.dtype), _vec(ss)]
        in_specs += [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(),
        ]
    args += [_vec(pw), _vec(bc), _vec(rc), _vec(nw)]
    in_specs += [pl.BlockSpec()] * 4

    scratch: list[Any] = [pltpu.VMEM((rows_pad, hidden), x.dtype)] + cube_scratch
    scratch += [
        pltpu.VMEM((2, r_tile, hidden), jnp.float32),
        pltpu.VMEM((2, r_tile, hidden), jnp.float32),
        pltpu.VMEM((2, r_tile, hidden), x.dtype),
    ]
    if has_shared:
        scratch.append(pltpu.VMEM((2, r_tile, hidden), x.dtype))
    scratch += [pltpu.SemaphoreType.DMA] * (8 if has_shared else 6)

    tag = (
        ("fp8_u8" if not use_u16 else "fp8_u16")
        if fp8_dynamic
        else "bf16"
    )
    sh_tag = "_shared" if has_shared else ""
    if use_v3:
        v2_tag = "_v3" + ("_xhbm" if x_in_hbm else "")
    else:
        v2_tag = ("_xhbm" if x_in_hbm else "") + ("_zs" if zero_spill else "")
    out_specs = (
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    out_shapes = (
        jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
        jax.ShapeDtypeStruct((rows, hidden), x.dtype),
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid=(),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_FUSED_AR_FRN_VMEM_LIMIT_BYTES,
            **({"disable_bounds_checks": True} if _no_bounds_checks() else {}),
        ),
        interpret=interpret,
        name=f"ergo_fused_cube3d{v2_tag}_ar_frn_{tag}{sh_tag}_n16_r{rows}",
    )(*args)


# Pre-registered TorchTPU sharded_jax_op cache (populated once outside torch.compile).
_OPS: dict[tuple[bool, bool], Any] = {}  # (fp8_dynamic, has_shared) -> op
_ARMED: bool = False
_ARMED_EPS: float | None = None
_ARMED_FP8_DYN: bool = False
_ARMED_CUBE3D: bool = False
# Cached module refs bound once in prebuild() so Dynamo traces zero inline imports.
_TORCH: Any = None
_SHAPE_VARIANTS: Any = None
_SMALL_AR_OP: Any = None


def reset() -> None:
    """Drop cached ops (for unit tests / communicator teardown)."""
    global _ARMED, _ARMED_EPS, _ARMED_FP8_DYN, _ARMED_CUBE3D
    global _TORCH, _SHAPE_VARIANTS, _SMALL_AR_OP
    _OPS.clear()
    _ARMED = False
    _ARMED_EPS = None
    _ARMED_FP8_DYN = False
    _ARMED_CUBE3D = False
    _TORCH = None
    _SHAPE_VARIANTS = None
    _SMALL_AR_OP = None


def is_armed() -> bool:
    return _ARMED


def prebuild(model: Any) -> bool:
    """Pre-register fixed-arity fused AR+FRN custom ops OUTSIDE ``torch.compile``.

    Must be invoked AFTER ``small_all_reduce_op.prebuild()`` (e.g. right after
    ``tpu_runner._install_model_all_reduce()``). No-op unless
    ``ERGO_FUSED_AR_RESIDUAL_NORM=1`` and 16-core zero-copy ``hier_3stage`` is
    armed on an Ergo model.
    """
    global _ARMED, _ARMED_EPS, _ARMED_FP8_DYN, _ARMED_CUBE3D
    global _TORCH, _SHAPE_VARIANTS, _SMALL_AR_OP
    if not fused_ar_residual_norm_enabled():
        return False
    if _ARMED:
        return True

    import torch
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.distributed import small_all_reduce_op
    from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, build_ep_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.logger import init_logger

    log = init_logger(__name__)
    if (
        small_all_reduce_op._AR_OP is None
        or small_all_reduce_op._RANK is None
        or small_all_reduce_op._CORES != _NUM_CORES
        or small_ar.FORM_16 not in ("hier_3stage", "cube3d")
        or (small_ar.FORM_16 == "hier_3stage" and not small_ar._hier_3stage_zerocopy())
    ):
        log.info(
            "ERGO_FUSED_AR_RESIDUAL_NORM skipped: requires armed 16-core "
            "zero-copy hier_3stage or cube3d small_all_reduce (cores=%d, form_16=%s, zc=%s).",
            small_all_reduce_op._CORES,
            small_ar.FORM_16,
            small_ar._hier_3stage_zerocopy(),
        )
        return False

    inner = getattr(model, "model", model)
    cfg = getattr(inner, "config", None)
    eps = getattr(cfg, "rms_norm_eps", None)
    if eps is None:
        return False
    eps = float(eps)

    mesh = build_ep_mesh()
    if mesh is None or mesh.shape.get(EP_AXIS_NAME) != _NUM_CORES:
        return False

    spec = PartitionSpec(EP_AXIS_NAME)
    want_fp8_dyn = small_all_reduce_op.FP8_WIRE_MODE in ("routed_dyn", "all_dyn")
    want_cube3d = bool(
        getattr(small_all_reduce_op, "_CUBE3D_16_VALID", False)
        and (small_ar.FORM_16 == "cube3d" or small_ar.cube3d_16_enabled())
    )
    m2p = getattr(small_all_reduce_op, "_MESH_TO_PHYS_CHIP", None) if want_cube3d else None

    def _register_pair(fp8_dyn: bool) -> None:
        tag = "fp8_dyn" if fp8_dyn else "bf16"

        def _body_plain(x, rank, residual, pw, bc, rc, nw):
            return fused_ar_residual_norm_jax(
                x,
                rank,
                residual,
                pw,
                bc,
                rc,
                nw,
                axis=EP_AXIS_NAME,
                eps=eps,
                fp8_dynamic=fp8_dyn,
                use_cube3d=want_cube3d,
                mesh_to_phys_chip=m2p,
            )

        def _fn_plain(
            x: jax.Array,
            rank: jax.Array,
            residual: jax.Array,
            pw: jax.Array,
            bc: jax.Array,
            rc: jax.Array,
            nw: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return jax.shard_map(
                _body_plain,
                mesh=mesh,
                in_specs=(spec,) * 7,
                out_specs=(spec, spec),
                check_vma=False,
            )(x, rank, residual, pw, bc, rc, nw)

        def _fake_plain(
            x: torch.Tensor,
            rank: torch.Tensor,
            residual: torch.Tensor,
            pw: torch.Tensor,
            bc: torch.Tensor,
            rc: torch.Tensor,
            nw: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                residual.new_empty(residual.shape, dtype=torch.float32),
                x.new_empty(x.shape, dtype=x.dtype),
            )

        c3d_suffix = "_cube3d" if want_cube3d else ""
        _OPS[(fp8_dyn, False)] = sharded_jax_op(
            f"pallas::ergo_fused_ar_frn_{tag}{c3d_suffix}",
            _fn_plain,
            mesh=mesh,
            input_partition_specs=(spec,) * 7,
            output_partition_specs=(spec, spec),
            fake=_fake_plain,
        )

        def _body_shared(x, rank, residual, shared, ss, pw, bc, rc, nw):
            return fused_ar_residual_norm_jax(
                x,
                rank,
                residual,
                pw,
                bc,
                rc,
                nw,
                shared=shared,
                ss=ss,
                axis=EP_AXIS_NAME,
                eps=eps,
                fp8_dynamic=fp8_dyn,
                use_cube3d=want_cube3d,
                mesh_to_phys_chip=m2p,
            )

        def _fn_shared(
            x: jax.Array,
            rank: jax.Array,
            residual: jax.Array,
            shared: jax.Array,
            ss: jax.Array,
            pw: jax.Array,
            bc: jax.Array,
            rc: jax.Array,
            nw: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return jax.shard_map(
                _body_shared,
                mesh=mesh,
                in_specs=(spec,) * 9,
                out_specs=(spec, spec),
                check_vma=False,
            )(x, rank, residual, shared, ss, pw, bc, rc, nw)

        def _fake_shared(
            x: torch.Tensor,
            rank: torch.Tensor,
            residual: torch.Tensor,
            shared: torch.Tensor,
            ss: torch.Tensor,
            pw: torch.Tensor,
            bc: torch.Tensor,
            rc: torch.Tensor,
            nw: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                residual.new_empty(residual.shape, dtype=torch.float32),
                x.new_empty(x.shape, dtype=x.dtype),
            )

        _OPS[(fp8_dyn, True)] = sharded_jax_op(
            f"pallas::ergo_fused_ar_frn_{tag}{c3d_suffix}_shared",
            _fn_shared,
            mesh=mesh,
            input_partition_specs=(spec,) * 9,
            output_partition_specs=(spec, spec),
            fake=_fake_shared,
        )

    _register_pair(False)
    if want_fp8_dyn:
        _register_pair(True)

    _ARMED = True
    _ARMED_EPS = eps
    _ARMED_FP8_DYN = want_fp8_dyn
    _ARMED_CUBE3D = want_cube3d
    _TORCH = torch
    _SHAPE_VARIANTS = shape_variants
    _SMALL_AR_OP = small_all_reduce_op
    log.info(
        "ERGO_FUSED_AR_RESIDUAL_NORM armed: 16c %s + FRN_V2 "
        "(eps=%g, fp8_dyn=%s, m2p=%s, max_rows=%d, r_tile=%d).",
        "cube3d+hier3" if want_cube3d else "hier_3stage_zc",
        eps,
        want_fp8_dyn,
        m2p,
        small_all_reduce_op.MAX_ROWS,
        _ROW_TILE,
    )
    return True


def can_use_fused_ar_residual_norm(
    x: Any,
    residual: Any,
    *,
    eps: float,
    routed: bool = False,
    has_shared: bool = False,
) -> tuple[bool, bool]:
    """Check inside traced forward whether the fused AR+FRN op should fire.

    Returns ``(eligible, use_fp8_dyn)``. Reads zero env vars and imports
    nothing on the hot path.
    """
    if not _ARMED or _ARMED_EPS != float(eps):
        return False, False
    torch_mod = _TORCH
    sv = _SHAPE_VARIANTS
    sar = _SMALL_AR_OP
    if (
        torch_mod is None
        or sv is None
        or sar is None
        or not torch_mod.compiler.is_compiling()
        or not sar._in_warmup()
        or not sv.can_branch_on_token_count()
        or sar._RANK is None
    ):
        return False, False
    if (
        x.ndim != 2
        or residual.ndim != 2
        or x.dtype != torch_mod.bfloat16
        or residual.dtype != torch_mod.float32
        or x.shape != residual.shape
    ):
        return False, False
    rows, hidden = int(x.shape[0]), int(x.shape[1])
    if (
        rows < _ROW_TILE
        or rows < sar.MIN_ROWS
        or rows % _ROW_TILE != 0
        or rows > sar.MAX_ROWS
        or hidden % (_NUM_CORES * LANES) != 0
    ):
        return False, False

    use_fp8_dyn = bool(
        _ARMED_FP8_DYN and sar._should_use_fp8_wire(rows, routed=routed)
    )
    if (use_fp8_dyn, has_shared) not in _OPS:
        return False, False
    use_cube3d = bool(
        _ARMED_CUBE3D
        and rows >= cube3d_min_rows()
        and small_ar.can_use_cube3d_16(
            rows,
            hidden,
            num_cores=_NUM_CORES,
            use_fp8_wire=use_fp8_dyn,
            fp8_dynamic=use_fp8_dyn,
        )
        and fits_vmem_budget(
            rows,
            hidden,
            fp8_dynamic=use_fp8_dyn,
            has_shared=has_shared,
            use_cube3d=True,
        )
    )
    if not use_cube3d and not fits_vmem_budget(
        rows,
        hidden,
        fp8_dynamic=use_fp8_dyn,
        has_shared=has_shared,
        use_cube3d=False,
    ):
        return False, False
    return True, use_fp8_dyn


def run_fused_ar_residual_norm(
    x: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    *,
    use_fp8_dyn: bool,
    shared: Any | None = None,
    shared_scale: Any | None = None,
) -> tuple[Any, Any]:
    """Invoke the pre-registered fused AR+FRN op inside ``@torch.compile``."""
    sar = _SMALL_AR_OP
    assert sar is not None
    rank = sar._RANK
    assert rank is not None
    # Lift _RANK BEFORE post_weight/branch_coef/residual_coef/next_weight so
    # non-SP and SP shape_variants traces share identical FX placeholder order
    # (zero runtime cost: integer v - v folds away completely in XLA).
    x_in = sar.retain(x.contiguous())
    has_shared = shared is not None
    op = _OPS[(bool(use_fp8_dyn), has_shared)]
    # Lift shared_scale BEFORE (post_weight, branch_coef, residual_coef, next_weight)
    # to match ergo_residual_norm / fused_residual_norm FX placeholder order!
    if has_shared:
        assert shared_scale is not None
        ss = shared_scale.float().reshape(1, -1).contiguous()
    else:
        ss = None
    pw = post_weight.float().reshape(1, -1).contiguous()
    bc = branch_coef.float().reshape(1, -1).contiguous()
    rc = residual_coef.float().reshape(1, -1).contiguous()
    nw = next_weight.float().reshape(1, -1).contiguous()
    if has_shared:
        assert ss is not None
        return op(
            x_in,
            rank,
            residual.contiguous(),
            shared.to(x.dtype).contiguous(),
            ss,
            pw,
            bc,
            rc,
            nw,
        )
    return op(x_in, rank, residual.contiguous(), pw, bc, rc, nw)

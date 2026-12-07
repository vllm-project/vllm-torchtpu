# SPDX-License-Identifier: Apache-2.0
"""Pallas TPU vector kernels for vocabulary-parallel speculative verification.

1. `vp_topp_cand_mass`: multi-candidate top-p probability mass per row over a
   256-column-aligned shard (`[m, n_pad] f32` x `[num_cand, m] f32` ->
   `[num_cand, m] f32`), streaming `(8, block_n)` 2-D tiles through VMEM so
   every candidate threshold is evaluated in VREGs in a single pass.
2. `vp_post_topp_race_and_mass`: fused post-top-p draft probability, kept-set
   probability mass, stateless Threefry-2x32-20 uniform generation in VREGs,
   and exponential race `(max_score, global_id)` in a single pass over
   `probs_pad` (`[m, n_pad] f32` -> `[m, 4] f32`), eliminating materialization
   of `[m, n]` uniforms in HBM and merging the two post-top-p TP collectives
   into one `[m, 4] f32` VMEM all-gather.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANE = 128
SUBLANE_F32 = 8
MAX_N_PAD = 32768
MAX_CAND = 16

_THREEFRY_C240 = 0x1BD11BDA
_THREEFRY_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_INV_2POW24 = 1.0 / 16777216.0

_CAND_MASS_OP: Any = None
_POST_TOPP_OP: Any = None


def _pad_rows_8(m: int) -> int:
    return max(SUBLANE_F32, ((m + SUBLANE_F32 - 1) // SUBLANE_F32) * SUBLANE_F32)


def _pick_block_n(n_pad: int) -> int:
    if n_pad % 1024 == 0:
        return 1024
    if n_pad % 512 == 0:
        return 512
    return 256


def _kernel_topp_cand_mass(p_ref, thr_ref, out_ref, *, num_cand: int, block_n: int):
    j = pl.program_id(1)
    z = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.float32)

    @pl.when(j == 0)
    def _init():
        for k in range(num_cand):
            out_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] = z

    thr_vregs = [
        thr_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] for k in range(num_cand)
    ]
    acc_vregs = [
        out_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] for k in range(num_cand)
    ]
    for c in range(0, block_n, LANE):
        pc = p_ref[:, c : c + LANE]
        for k in range(num_cand):
            acc_vregs[k] = acc_vregs[k] + jnp.where(pc >= thr_vregs[k], pc, z)
    for k in range(num_cand):
        out_ref[k * SUBLANE_F32 : (k + 1) * SUBLANE_F32, :] = acc_vregs[k]


@functools.cache
def _build_topp_cand_mass(m_pad: int, n_pad: int, num_cand: int):
    block_n = _pick_block_n(n_pad)
    num_row_blocks = m_pad // SUBLANE_F32
    num_col_blocks = n_pad // block_n
    cand_rows = num_cand * SUBLANE_F32
    total_cand_rows = num_row_blocks * cand_rows
    kern = functools.partial(
        _kernel_topp_cand_mass, num_cand=num_cand, block_n=block_n
    )
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((total_cand_rows, LANE), jnp.float32),
        grid=(num_row_blocks, num_col_blocks),
        in_specs=[
            pl.BlockSpec((SUBLANE_F32, block_n), lambda i, j: (i, j)),
            pl.BlockSpec((cand_rows, LANE), lambda i, j: (i, 0)),
        ],
        out_specs=pl.BlockSpec((cand_rows, LANE), lambda i, j: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        name=f"vp_topp_cand_mass_m{m_pad}_n{n_pad}_c{num_cand}",
    )


def vp_topp_cand_mass(probs_pad: jax.Array, thresholds: jax.Array) -> jax.Array:
    """Candidate probability mass `[num_cand, m]` f32 for `probs_pad >= thresholds`."""
    m, n_pad = probs_pad.shape
    num_cand = thresholds.shape[0]
    if (
        m == 0
        or num_cand == 0
        or num_cand > MAX_CAND
        or n_pad == 0
        or n_pad % 256 != 0
        or n_pad > MAX_N_PAD
        or probs_pad.dtype != jnp.float32
        or thresholds.dtype != jnp.float32
    ):
        return jnp.sum(
            jnp.where(
                probs_pad[None, :, :] >= thresholds[:, :, None],
                probs_pad[None, :, :],
                0.0,
            ),
            axis=-1,
        )

    m_pad = _pad_rows_8(m)
    num_row_blocks = m_pad // SUBLANE_F32
    p_in = (
        probs_pad
        if m_pad == m
        else jnp.pad(probs_pad, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    thr_pad = (
        thresholds
        if m_pad == m
        else jnp.pad(thresholds, ((0, 0), (0, m_pad - m)), constant_values=0.0)
    )
    thr_2d = jnp.broadcast_to(
        thr_pad.reshape(num_cand, num_row_blocks, SUBLANE_F32)
        .transpose(1, 0, 2)
        .reshape(num_row_blocks * num_cand * SUBLANE_F32, 1),
        (num_row_blocks * num_cand * SUBLANE_F32, LANE),
    )
    out_2d = _build_topp_cand_mass(m_pad, n_pad, num_cand)(p_in, thr_2d)
    masses = (
        jnp.sum(out_2d, axis=-1)
        .reshape(num_row_blocks, num_cand, SUBLANE_F32)
        .transpose(1, 0, 2)
        .reshape(num_cand, m_pad)
    )
    return masses[:, :m]


def _threefry2x32_20_pair_i32(
    row_ids_i32: jax.Array,
    col_ctr_i32: jax.Array,
    k0: jax.Array,
    k1: jax.Array,
    k2: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    x0 = row_ids_i32 + k0
    x1 = col_ctr_i32 + k1
    ks = (k0, k1, k2)
    for r in range(20):
        rot = _THREEFRY_ROTS[r & 7]
        x0 = x0 + x1
        rot_x1 = jnp.bitwise_or(
            jnp.left_shift(x1, jnp.int32(rot)),
            jax.lax.shift_right_logical(x1, jnp.int32(32 - rot)),
        )
        x1 = jnp.bitwise_xor(rot_x1, x0)
        if (r & 3) == 3:
            s_inj = (r + 1) >> 2
            x0 = x0 + ks[s_inj % 3]
            x1 = x1 + ks[(s_inj + 1) % 3] + jnp.int32(s_inj)
    scale = jnp.float32(_INV_2POW24)
    u0 = jax.lax.shift_right_logical(x0, jnp.int32(8)).astype(jnp.float32) * scale
    u1 = jax.lax.shift_right_logical(x1, jnp.int32(8)).astype(jnp.float32) * scale
    return u0, u1


def _kernel_post_topp_race_and_mass(
    p_ref,
    thr_ref,
    excl_ref,
    smem_ref,
    draft_ref,
    mass_ref,
    rval_ref,
    ridx_ref,
    *,
    block_n: int,
):
    i = pl.program_id(0)
    j = pl.program_id(1)

    z_f32 = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.float32)
    z_i32 = jnp.zeros((SUBLANE_F32, LANE), dtype=jnp.int32)
    neg_inf = jnp.full((SUBLANE_F32, LANE), -jnp.inf, dtype=jnp.float32)

    @pl.when(j == 0)
    def _init():
        draft_ref[...] = z_f32
        mass_ref[...] = z_f32
        rval_ref[...] = neg_inf
        ridx_ref[...] = z_i32

    num_org_vec = jnp.full((SUBLANE_F32, LANE), smem_ref[0], dtype=jnp.int32)
    k0_vec = jnp.full((SUBLANE_F32, LANE), smem_ref[2], dtype=jnp.int32)
    k1_vec = jnp.full((SUBLANE_F32, LANE), smem_ref[3], dtype=jnp.int32)
    k2_vec = jnp.full((SUBLANE_F32, LANE), smem_ref[4], dtype=jnp.int32)
    ctr_base_scalar = smem_ref[5] + j * (block_n // 2)
    ctr_base_vec = jnp.full((SUBLANE_F32, LANE), ctr_base_scalar, dtype=jnp.int32)
    col_base_vec = jnp.full((SUBLANE_F32, LANE), j * block_n, dtype=jnp.int32)
    row_base_vec = jnp.full((SUBLANE_F32, LANE), i * SUBLANE_F32, dtype=jnp.int32)

    thr_vec = thr_ref[...]
    excl_vec = excl_ref[...]

    draft_acc = draft_ref[...]
    mass_acc = mass_ref[...]
    race_val = rval_ref[...]
    race_idx = ridx_ref[...]

    row_iota = jax.lax.broadcasted_iota(jnp.int32, (SUBLANE_F32, LANE), 0)
    lane_iota = jax.lax.broadcasted_iota(jnp.int32, (SUBLANE_F32, LANE), 1)
    row_ids_i32 = row_base_vec + row_iota

    tiny_vec = jnp.full((SUBLANE_F32, LANE), jnp.finfo(jnp.float32).tiny, dtype=jnp.float32)
    u_max_vec = jnp.full(
        (SUBLANE_F32, LANE), 1.0 - jnp.finfo(jnp.float32).eps, dtype=jnp.float32
    )

    for c in range(0, block_n, 256):
        col_ctr = ctr_base_vec + jnp.int32((c // 256) * LANE) + lane_iota
        u0, u1 = _threefry2x32_20_pair_i32(
            row_ids_i32, col_ctr, k0_vec, k1_vec, k2_vec
        )
        p0 = p_ref[:, c : c + LANE]
        p1 = p_ref[:, c + LANE : c + 256]
        col0 = col_base_vec + jnp.int32(c) + lane_iota
        col1 = col_base_vec + jnp.int32(c + LANE) + lane_iota
        for p_chunk, u_chunk, col_ids in ((p0, u0, col0), (p1, u1, col1)):
            in_shard = col_ids < num_org_vec
            kept = in_shard & (p_chunk >= thr_vec)
            is_excl = col_ids == excl_vec
            draft_acc = draft_acc + jnp.where(kept & is_excl, p_chunk, z_f32)
            mass_acc = mass_acc + jnp.where(kept, p_chunk, z_f32)
            u_clamped = jnp.minimum(jnp.maximum(u_chunk, tiny_vec), u_max_vec)
            exp_noise = -jnp.log(u_clamped)
            residual = jnp.where(kept & (~is_excl), p_chunk, z_f32)
            score = jnp.where(in_shard, residual / (exp_noise + tiny_vec), neg_inf)
            better = score > race_val
            race_val = jnp.where(better, score, race_val)
            race_idx = jnp.where(better, col_ids, race_idx)

    draft_ref[...] = draft_acc
    mass_ref[...] = mass_acc
    rval_ref[...] = race_val
    ridx_ref[...] = race_idx


@functools.cache
def _build_post_topp_race_and_mass(m_pad: int, n_pad: int):
    block_n = _pick_block_n(n_pad)
    num_row_blocks = m_pad // SUBLANE_F32
    num_col_blocks = n_pad // block_n
    kern = functools.partial(_kernel_post_topp_race_and_mass, block_n=block_n)
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((m_pad, LANE), jnp.int32),
        ),
        grid=(num_row_blocks, num_col_blocks),
        in_specs=[
            pl.BlockSpec((SUBLANE_F32, block_n), lambda i, j: (i, j)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
            pl.BlockSpec((SUBLANE_F32, LANE), lambda i, j: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        name=f"vp_post_topp_race_mass_m{m_pad}_n{n_pad}",
    )


def vp_post_topp_race_and_mass(
    probs_pad: jax.Array,
    eff_thr: jax.Array,
    local_excl: jax.Array,
    rng_key: jax.Array,
    meta: jax.Array,
) -> jax.Array:
    """Fused `[m, 4] f32 = [draft_prob, kept_mass, race_max, race_gid]` per row."""
    m, n_pad = probs_pad.shape
    half_pad = n_pad // 2
    kb = rng_key.astype(jnp.int32)
    k0 = jnp.bitwise_xor(jnp.left_shift(kb[0], jnp.int32(9)), kb[1])
    k1 = jnp.bitwise_xor(jnp.left_shift(kb[2], jnp.int32(9)), kb[3])
    k2 = jnp.bitwise_xor(jnp.bitwise_xor(k0, k1), jnp.int32(_THREEFRY_C240))

    num_org = meta[0].astype(jnp.int32)
    vocab_start = meta[1].astype(jnp.int32)
    shard_width = jnp.maximum(meta[2].astype(jnp.int32), jnp.int32(1))
    counter_start = (vocab_start // shard_width) * jnp.int32(half_pad)

    if m == 0 or n_pad == 0 or n_pad % 256 != 0 or n_pad > MAX_N_PAD:
        row_ids_i32 = jnp.arange(m, dtype=jnp.int32)[:, None]
        col_ctr_i32 = counter_start + jnp.arange(
            max(1, (n_pad + 1) // 2), dtype=jnp.int32
        )[None, :]
        u0, u1 = _threefry2x32_20_pair_i32(row_ids_i32, col_ctr_i32, k0, k1, k2)
        if n_pad > 0 and n_pad % 256 == 0:
            u = jnp.concatenate(
                [u0.reshape(m, -1, LANE), u1.reshape(m, -1, LANE)], axis=2
            ).reshape(m, n_pad)
        else:
            u = jnp.concatenate([u0, u1], axis=-1)[:, :n_pad]
        cols = jnp.arange(n_pad, dtype=jnp.int32)[None, :]
        in_shard = cols < num_org
        kept = in_shard & (probs_pad >= eff_thr[:, None])
        is_excl = cols == local_excl[:, None]
        draft_prob = jnp.sum(
            jnp.where(kept & is_excl, probs_pad, 0.0), axis=-1, keepdims=True
        )
        kept_mass = jnp.sum(jnp.where(kept, probs_pad, 0.0), axis=-1, keepdims=True)
        tiny = jnp.float32(jnp.finfo(jnp.float32).tiny)
        u_max = jnp.float32(1.0 - jnp.finfo(jnp.float32).eps)
        exp_noise = -jnp.log(jnp.clip(u, tiny, u_max))
        residual = jnp.where(kept & (~is_excl), probs_pad, 0.0)
        scores = jnp.where(in_shard, residual / (exp_noise + tiny), -jnp.inf)
        win_idx = jnp.argmax(scores, axis=-1, keepdims=True).astype(jnp.int32)
        race_max = jnp.take_along_axis(scores, win_idx, axis=-1)
        race_gid = (win_idx + vocab_start).astype(jnp.float32)
        return jnp.concatenate([draft_prob, kept_mass, race_max, race_gid], axis=-1)

    m_pad = _pad_rows_8(m)
    p_in = (
        probs_pad
        if m_pad == m
        else jnp.pad(probs_pad, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    thr_col = eff_thr.astype(jnp.float32).reshape(m, 1)
    thr_pad = (
        thr_col
        if m_pad == m
        else jnp.pad(thr_col, ((0, m_pad - m), (0, 0)), constant_values=0.0)
    )
    excl_col = local_excl.astype(jnp.int32).reshape(m, 1)
    excl_pad = (
        excl_col
        if m_pad == m
        else jnp.pad(excl_col, ((0, m_pad - m), (0, 0)), constant_values=-1)
    )
    thr_in = jnp.broadcast_to(thr_pad, (m_pad, LANE))
    excl_in = jnp.broadcast_to(excl_pad, (m_pad, LANE))
    smem_i32 = jnp.stack(
        [
            num_org,
            vocab_start,
            k0,
            k1,
            k2,
            counter_start,
        ]
    )
    draft_2d, mass_2d, rval_2d, ridx_2d = _build_post_topp_race_and_mass(m_pad, n_pad)(
        p_in, thr_in, excl_in, smem_i32
    )
    draft_prob = jnp.sum(draft_2d[:m], axis=-1, keepdims=True)
    kept_mass = jnp.sum(mass_2d[:m], axis=-1, keepdims=True)
    rv = rval_2d[:m]
    ri = ridx_2d[:m]
    race_max = jnp.max(rv, axis=-1, keepdims=True)
    win_idx = jnp.min(
        jnp.where(rv == race_max, ri, jnp.int32(0x7FFFFFFF)),
        axis=-1,
        keepdims=True,
    )
    win_idx = jnp.where(race_max == -jnp.inf, jnp.int32(0), win_idx)
    race_gid = (win_idx + vocab_start).astype(jnp.float32)
    return jnp.concatenate([draft_prob, kept_mass, race_max, race_gid], axis=-1)


def get_vp_topp_cand_mass_op() -> Any:
    """Torch op `(probs_pad [m, n_pad] f32, thresholds [num_cand, m] f32) -> [num_cand, m] f32`."""
    global _CAND_MASS_OP
    if _CAND_MASS_OP is None:
        import torch
        from torch_tpu._internal import pallas

        op = pallas.jax_op("pallas::vp_topp_cand_mass", vp_topp_cand_mass)
        op.register_fake(
            lambda probs_pad, thresholds: torch.empty(
                thresholds.shape[0],
                probs_pad.shape[0],
                dtype=torch.float32,
                device=probs_pad.device,
            )
        )
        _CAND_MASS_OP = op
    return _CAND_MASS_OP


def get_vp_post_topp_race_and_mass_op() -> Any:
    """Torch op `(probs_pad, eff_thr, local_excl, rng_key, meta) -> [m, 4] f32`."""
    global _POST_TOPP_OP
    if _POST_TOPP_OP is None:
        import torch
        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            "pallas::vp_post_topp_race_and_mass", vp_post_topp_race_and_mass
        )
        op.register_fake(
            lambda probs_pad, eff_thr, local_excl, rng_key, meta: torch.empty(
                probs_pad.shape[0], 4, dtype=torch.float32, device=probs_pad.device
            )
        )
        _POST_TOPP_OP = op
    return _POST_TOPP_OP


def prebuild_vp_spec_verify_ops() -> None:
    """Register both `pallas.jax_op`s outside `torch.compile` traces."""
    get_vp_topp_cand_mass_op()
    get_vp_post_topp_race_and_mass_op()

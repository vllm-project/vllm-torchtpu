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
"""Fused Pallas TPU LM-head projection + FlashNucleus lane-parallel monoid.

Computes ``x @ W`` and accumulates the 128-lane online softmax + top-``K_lane``
monoid (plus optional Threefry-2x32-20 online Gumbel-max) tile by tile inside
VMEM, avoiding ``[B, V_shard]`` HBM logit materialization when shard logits
exceed the VMEM spill threshold.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from vllm_torchtpu.kernels.flash_nucleus.kernel import (
    DEFAULT_K_LANE,
    INT32_MAX,
    LANE_WIDTH,
    LOG2E,
    NEG_INF,
    SUBLANE_WIDTH,
    ShardMonoid,
    _apply_logit_postprocess,
    _dot_lm_head,
    _gumbel_from_uniform,
    _resolve_logit_dtype,
    _threefry2x32_uniform,
)

# Default double-buffered weight DMA tile fraction of per-core VMEM:
# 1/16 of VMEM keeps Mosaic weight double-buffering active alongside the monoid
# scratch buffers (e.g. 2 MiB on 32 MiB VMEM, 4 MiB on 64 MiB VMEM).
_WEIGHT_TILE_VMEM_DIVISOR = 16
# Cap estimated kernel tiles + monoid scratch at 70% of VMEM so Mosaic retains
# 30% headroom for compiler temporaries and register spills.
_VMEM_BUDGET_FRACTION = 0.70
# Pass 7/8 of VMEM as Mosaic's hard vmem_limit_bytes ceiling (above the 70%
# analytic budget, below physical capacity).
_VMEM_LIMIT_FRACTION = 0.875
_DEFAULT_VMEM_BYTES = 64 * 1024 * 1024
_SUPPORTED_PALLAS_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))


def tpu_vmem_capacity_bytes() -> int:
    """Queries per-core TPU VMEM capacity at runtime."""
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def is_pallas_supported(
    hidden_size: int,
    shard_vocab: int,
    weight_dtype: DTypeLike,
    *,
    x_dtype: DTypeLike | None = None,
) -> bool:
    """Hard support envelope for the fused Pallas LM-head + monoid kernel.

    Admits bf16 and fp32 weights (and bf16 or fp32 activations when ``x_dtype``
    is provided, including mixed bf16/fp32 pairs) with lane-aligned hidden and
    shard-vocab dimensions.
    """
    if jnp.dtype(weight_dtype) not in _SUPPORTED_PALLAS_DTYPES:
        return False
    if x_dtype is not None and jnp.dtype(x_dtype) not in _SUPPORTED_PALLAS_DTYPES:
        return False
    return (
        hidden_size >= LANE_WIDTH
        and hidden_size % LANE_WIDTH == 0
        and shard_vocab >= LANE_WIDTH
        and shard_vocab % LANE_WIDTH == 0
    )


def _est_vmem_bytes(
    b_m: int,
    b_v: int,
    b_k: int,
    hidden_size: int,
    weight_itemsize: int = 2,
    k_lane: int = DEFAULT_K_LANE,
    *,
    x_itemsize: int | None = None,
) -> int:
    """Analytic VMEM estimate for double-buffered tiles and monoid scratch."""
    eff_x_itemsize = weight_itemsize if x_itemsize is None else x_itemsize
    weight_2x = 2 * b_v * b_k * weight_itemsize
    x_2x = 2 * b_m * b_k * eff_x_itemsize
    # Mixed bf16/fp32 casts the narrower operand tile to fp32 in VMEM before
    # Precision.HIGHEST dot_general.
    mixed_cast_tmp = 0
    if eff_x_itemsize < weight_itemsize:
        mixed_cast_tmp = b_m * b_k * 4
    elif weight_itemsize < eff_x_itemsize:
        mixed_cast_tmp = b_v * b_k * 4
    acc_and_z = (2 if b_k < hidden_size else 1) * b_m * b_v * 4
    # Double-buffered inv_2d and optional seed0/seed1 plus stripe temporaries.
    inv_seed_and_tmp = b_m * LANE_WIDTH * 4 * (6 + 4)
    # m, l, r, optional (gv, gi, gz), plus k_lane (val, id) planes.
    monoid_planes = 6 + 2 * k_lane
    monoid_scratch = b_m * LANE_WIDTH * 4 * monoid_planes
    out_2x = 2 * b_m * LANE_WIDTH * 4 * monoid_planes
    return (
        weight_2x
        + x_2x
        + mixed_cast_tmp
        + acc_and_z
        + inv_seed_and_tmp
        + monoid_scratch
        + out_2x
    )


def select_block_sizes(
    batch_size: int,
    hidden_size: int,
    shard_vocab: int,
    weight_itemsize: int = 2,
    k_lane: int = DEFAULT_K_LANE,
    vmem_capacity_bytes: int | None = None,
    *,
    x_itemsize: int | None = None,
) -> tuple[int, int, int]:
    """Derives ``(b_m, b_v, b_k)`` from shapes and per-core VMEM capacity.

    Keeps weight DMAs double-buffered (``<= vmem // 16``) and caps ``b_m`` so
    double-buffered tiles, accumulator, seeds, and monoid scratch fit inside
    70% of the device's ``vmem_capacity_bytes`` (benchmarked on v6e).
    """
    vmem_bytes = (
        _DEFAULT_VMEM_BYTES if vmem_capacity_bytes is None else vmem_capacity_bytes
    )
    max_weight_tile_bytes = max(
        LANE_WIDTH * LANE_WIDTH * weight_itemsize,
        vmem_bytes // _WEIGHT_TILE_VMEM_DIVISOR,
    )
    b_v = LANE_WIDTH
    for cand_bv in (1024, 512, 256, 128):
        if shard_vocab % cand_bv == 0:
            b_v = cand_bv
            break

    max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (b_v * weight_itemsize))
    b_k = LANE_WIDTH
    k_units = hidden_size // LANE_WIDTH
    for u in range(min(k_units, max_bk // LANE_WIDTH), 0, -1):
        if k_units % u == 0:
            b_k = u * LANE_WIDTH
            break

    # Prefer b_v=512 if b_v=1024 forced a tiny b_k (< 512) while 512 gives >= 2x b_k.
    if b_v == 1024 and b_k < 512 and shard_vocab % 512 == 0:
        alt_max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (512 * weight_itemsize))
        for u in range(min(k_units, alt_max_bk // LANE_WIDTH), 0, -1):
            if k_units % u == 0:
                if u * LANE_WIDTH >= 2 * b_k:
                    b_v = 512
                    b_k = u * LANE_WIDTH
                break

    vmem_budget = int(vmem_bytes * _VMEM_BUDGET_FRACTION)

    max_needed = max(SUBLANE_WIDTH, ((batch_size + 7) // 8) * 8)
    max_fit_bm = SUBLANE_WIDTH
    for cand_bm in (512, 256, 128, 64, 32, 16, 8):
        if (
            _est_vmem_bytes(
                cand_bm,
                b_v,
                b_k,
                hidden_size,
                weight_itemsize,
                k_lane,
                x_itemsize=x_itemsize,
            )
            <= vmem_budget
        ):
            max_fit_bm = cand_bm
            break

    if max_needed <= max_fit_bm:
        b_m = max_needed
    else:
        n_blocks = (max_needed + max_fit_bm - 1) // max_fit_bm
        b_m = min(
            max_fit_bm,
            (((max_needed + n_blocks - 1) // n_blocks + 7) // 8) * 8,
        )
    return b_m, b_v, b_k


def flash_nucleus_shard_pallas(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
    b_m: int | None = None,
    b_v: int | None = None,
    b_k: int | None = None,
) -> ShardMonoid:
    """Fused Pallas LM-head projection + lane-parallel certified monoid.

    Returns ``(m_shard, l_shard, theta_shard, greedy_id, cand_vals, cand_ids,
    gumbel_val, gumbel_id, gumbel_z)`` with leading dimension ``B``.
    """
    assert k_lane >= 1, f"k_lane must be >= 1, got {k_lane}"
    assert scale > 0.0, f"scale must be > 0, got {scale}"
    assert soft_cap is None or soft_cap > 0.0, f"soft_cap must be > 0, got {soft_cap}"

    batch_size, hidden_size = x.shape
    shard_vocab = weight.shape[1] if weight_transposed else weight.shape[0]
    vmem_capacity = tpu_vmem_capacity_bytes()
    vmem_limit = int(vmem_capacity * _VMEM_LIMIT_FRACTION)
    auto_bm, auto_bv, auto_bk = select_block_sizes(
        batch_size,
        hidden_size,
        shard_vocab,
        weight.dtype.itemsize,
        k_lane=k_lane,
        vmem_capacity_bytes=vmem_capacity,
        x_itemsize=x.dtype.itemsize,
    )
    eff_bm = auto_bm if b_m is None else min(b_m, auto_bm)
    eff_bv = auto_bv if b_v is None else b_v
    eff_bk = auto_bk if b_k is None else b_k
    assert eff_bm >= SUBLANE_WIDTH and eff_bm % SUBLANE_WIDTH == 0
    assert shard_vocab % eff_bv == 0 and hidden_size % eff_bk == 0
    assert eff_bv % LANE_WIDTH == 0 and eff_bk % LANE_WIDTH == 0

    b_pad = ((batch_size + eff_bm - 1) // eff_bm) * eff_bm
    pad_m = b_pad - batch_size
    x_in = jnp.pad(x, ((0, pad_m), (0, 0))) if pad_m else x
    inv_pad = (
        jnp.pad(inv_temp, ((0, pad_m),), constant_values=1.0) if pad_m else inv_temp
    )
    inv_2d = jnp.repeat(inv_pad[:, None], LANE_WIDTH, axis=1)
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    vstart_s = vocab_start.astype(jnp.int32).reshape(())
    meta_smem = jnp.stack([valid_v, vstart_s])

    s0_2d: jax.Array | None = None
    s1_2d: jax.Array | None = None
    if with_gumbel:
        assert seed0 is not None and seed1 is not None
        s0_p = jnp.pad(seed0, ((0, pad_m),), constant_values=0) if pad_m else seed0
        s1_p = jnp.pad(seed1, ((0, pad_m),), constant_values=0) if pad_m else seed1
        s0_2d = jnp.repeat(s0_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)
        s1_2d = jnp.repeat(s1_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)

    num_m = b_pad // eff_bm
    num_v = shard_vocab // eff_bv
    num_k = hidden_size // eff_bk
    n_stripes = eff_bv // LANE_WIDTH
    k_tot = k_lane * LANE_WIDTH
    dot_dims = (
        (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    )
    out_dtype = _resolve_logit_dtype(x.dtype, weight.dtype, keep_fp32_logits)
    is_2d = num_k == 1

    def _monoid_body(
        z, m_i, v_i, inv_ref, meta_ref, outs_refs, scratch_refs, seed_refs
    ):
        m_out, l_out, th_out, cv_out, ci_out = outs_refs[:5]
        m_l_ref, l_l_ref, r_ref, vs_ref, is_ref = scratch_refs[:5]
        gv_out, gi_out, gz_out = outs_refs[5:8] if with_gumbel else (None, None, None)
        gv_ref, gi_ref, gz_ref = (
            scratch_refs[5:8] if with_gumbel else (None, None, None)
        )
        s0_ref, s1_ref = seed_refs if with_gumbel else (None, None)

        z = _apply_logit_postprocess(
            z,
            out_dtype=out_dtype,
            scale=scale,
            soft_cap=soft_cap,
            enforce_xla_round=False,
        )
        inv_t = inv_ref[...]
        valid_limit = meta_ref[0]
        v_offset = meta_ref[1]
        lane_iota = lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 1)
        base_v = v_i * eff_bv
        neg_inf = jnp.full((eff_bm, LANE_WIDTH), NEG_INF, dtype=jnp.float32)

        @pl.when(v_i == 0)
        def _init():
            m_l_ref[...] = neg_inf
            l_l_ref[...] = jnp.zeros((eff_bm, LANE_WIDTH), dtype=jnp.float32)
            r_ref[...] = neg_inf
            for s in range(k_lane):
                vs_ref[s, :, :] = neg_inf
                is_ref[s, :, :] = jnp.full((eff_bm, LANE_WIDTH), -1, dtype=jnp.int32)
            if with_gumbel:
                assert gv_ref is not None and gi_ref is not None and gz_ref is not None
                gv_ref[...] = neg_inf
                gi_ref[...] = jnp.full((eff_bm, LANE_WIDTH), INT32_MAX, dtype=jnp.int32)
                gz_ref[...] = neg_inf

        def _update_tile(*, padded: bool) -> None:
            m_lane = m_l_ref[...]
            l_lane = l_l_ref[...]
            r_rem = r_ref[...]
            vs = [vs_ref[s, :, :] for s in range(k_lane)]
            ids = [is_ref[s, :, :] for s in range(k_lane)]
            g_val = g_id = g_z = s0 = s1 = row_iota = None
            if with_gumbel:
                assert (
                    gv_ref is not None
                    and gi_ref is not None
                    and gz_ref is not None
                    and s0_ref is not None
                    and s1_ref is not None
                )
                g_val = gv_ref[...]
                g_id = gi_ref[...]
                g_z = gz_ref[...]
                s0 = s0_ref[...]
                s1 = s1_ref[...]
                row_iota = (
                    m_i * eff_bm
                    + lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 0)
                ).astype(jnp.uint32)

            stripes, s_ids, s_valid = [], [], []
            tile_m = neg_inf
            for st in range(n_stripes):
                local_id = base_v + st * LANE_WIDTH + lane_iota
                sc = z[:, st * LANE_WIDTH : (st + 1) * LANE_WIDTH] * inv_t
                if padded:
                    is_val = local_id < valid_limit
                    sc = jnp.where(is_val, sc, neg_inf)
                    s_valid.append(is_val)
                stripes.append(sc)
                s_ids.append(local_id + v_offset if with_gumbel else local_id)
                tile_m = jnp.maximum(tile_m, sc)

            m_new = jnp.maximum(m_lane, tile_m)
            l_acc = l_lane * jnp.exp2((m_lane - m_new) * LOG2E)
            for st in range(n_stripes):
                term = jnp.exp2((stripes[st] - m_new) * LOG2E)
                if padded:
                    term = jnp.where(s_valid[st], term, jnp.float32(0.0))
                l_acc = l_acc + term

            for st in range(n_stripes):
                cv, ci = stripes[st], s_ids[st]
                if with_gumbel:
                    assert (
                        s0 is not None
                        and s1 is not None
                        and g_val is not None
                        and g_id is not None
                        and g_z is not None
                        and row_iota is not None
                    )
                    u = _threefry2x32_uniform(s0, s1, ci.astype(jnp.uint32), row_iota)
                    gv = cv + _gumbel_from_uniform(u)
                    if padded:
                        gv = jnp.where(s_valid[st], gv, neg_inf)
                    g_gt = gv > g_val
                    g_val = jnp.where(g_gt, gv, g_val)
                    g_id = jnp.where(g_gt, ci, g_id)
                    g_z = jnp.where(g_gt, cv, g_z)
                for slot in range(k_lane):
                    gt = cv > vs[slot]
                    nv = jnp.where(gt, vs[slot], cv)
                    ni = jnp.where(gt, ids[slot], ci)
                    vs[slot] = jnp.where(gt, cv, vs[slot])
                    ids[slot] = jnp.where(gt, ci, ids[slot])
                    cv, ci = nv, ni
                r_rem = jnp.maximum(r_rem, cv)

            m_l_ref[...] = m_new
            l_l_ref[...] = l_acc
            r_ref[...] = r_rem
            for slot in range(k_lane):
                vs_ref[slot, :, :] = vs[slot]
                is_ref[slot, :, :] = ids[slot]
            if with_gumbel:
                assert (
                    gv_ref is not None
                    and gi_ref is not None
                    and gz_ref is not None
                    and g_val is not None
                    and g_id is not None
                    and g_z is not None
                )
                gv_ref[...] = g_val
                gi_ref[...] = g_id
                gz_ref[...] = g_z

        tile_unpadded = (base_v + eff_bv) <= valid_limit

        @pl.when(tile_unpadded)
        def _fast_unpadded():
            _update_tile(padded=False)

        @pl.when(~tile_unpadded)
        def _tail_padded():
            _update_tile(padded=True)

        @pl.when(v_i == num_v - 1)
        def _fin():
            m_new = m_l_ref[...]
            l_acc = l_l_ref[...]
            m_row = jnp.max(m_new, axis=-1, keepdims=True)
            l_row = jnp.sum(
                jnp.where(
                    l_acc > 0.0,
                    l_acc * jnp.exp2((m_new - m_row) * LOG2E),
                    jnp.float32(0.0),
                ),
                axis=-1,
                keepdims=True,
            )
            th_row = jnp.max(r_ref[...], axis=-1, keepdims=True)
            m_out[...] = jnp.broadcast_to(m_row, (eff_bm, LANE_WIDTH))
            l_out[...] = jnp.broadcast_to(l_row, (eff_bm, LANE_WIDTH))
            th_out[...] = jnp.broadcast_to(th_row, (eff_bm, LANE_WIDTH))
            for slot in range(k_lane):
                cv_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = vs_ref[
                    slot, :, :
                ]
                ci_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = is_ref[
                    slot, :, :
                ]
            if with_gumbel:
                assert (
                    gv_out is not None
                    and gi_out is not None
                    and gz_out is not None
                    and gv_ref is not None
                    and gi_ref is not None
                    and gz_ref is not None
                )
                g_val = gv_ref[...]
                g_id = gi_ref[...]
                gm = jnp.max(g_val, axis=-1, keepdims=True)
                gw = jnp.min(
                    jnp.where(g_val == gm, g_id, jnp.int32(INT32_MAX)),
                    axis=-1,
                    keepdims=True,
                )
                gz = jnp.max(
                    jnp.where((g_val == gm) & (g_id == gw), gz_ref[...], neg_inf),
                    axis=-1,
                    keepdims=True,
                )
                gv_out[...] = jnp.broadcast_to(gm, (eff_bm, LANE_WIDTH))
                gi_out[...] = jnp.broadcast_to(gw, (eff_bm, LANE_WIDTH))
                gz_out[...] = jnp.broadcast_to(gz, (eff_bm, LANE_WIDTH))

    n_in = 6 if with_gumbel else 4
    n_out = 8 if with_gumbel else 5

    def _kernel(*refs):
        x_r, w_r, inv_r, meta_r = refs[:4]
        seed_refs = refs[4:6] if with_gumbel else ()
        outs_refs = refs[n_in : n_in + n_out]
        rem = refs[n_in + n_out :]
        part = _dot_lm_head(x_r[...], w_r[...], dot_dims)
        m_i, v_i = pl.program_id(0), pl.program_id(1)
        if is_2d:
            _monoid_body(part, m_i, v_i, inv_r, meta_r, outs_refs, rem, seed_refs)
            return
        acc_r, scratch_refs = rem[0], rem[1:]
        k_i = pl.program_id(2)

        @pl.when(k_i == 0)
        def _z0():
            acc_r[...] = part

        @pl.when((k_i > 0) & (k_i < num_k - 1))
        def _za():
            acc_r[...] = acc_r[...] + part

        @pl.when(k_i == num_k - 1)
        def _zl():
            _monoid_body(
                acc_r[...] + part,
                m_i,
                v_i,
                inv_r,
                meta_r,
                outs_refs,
                scratch_refs,
                seed_refs,
            )

    row_idx = (lambda m, v: (m, 0)) if is_2d else (lambda m, v, k: (m, 0))
    if is_2d:
        x_spec = pl.BlockSpec((eff_bm, hidden_size), lambda m, v: (m, 0))
        w_spec = (
            pl.BlockSpec((hidden_size, eff_bv), lambda m, v: (0, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, hidden_size), lambda m, v: (v, 0))
        )
    else:
        x_spec = pl.BlockSpec((eff_bm, eff_bk), lambda m, v, k: (m, k))
        w_spec = (
            pl.BlockSpec((eff_bk, eff_bv), lambda m, v, k: (k, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, eff_bk), lambda m, v, k: (v, k))
        )

    in_specs = [
        x_spec,
        w_spec,
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    args: list[jax.Array] = [x_in, weight, inv_2d, meta_smem]
    out_shapes = [
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.int32),
    ]
    out_specs = [
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
    ]
    scratch_shapes = ([] if is_2d else [pltpu.VMEM((eff_bm, eff_bv), jnp.float32)]) + [
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.int32),
    ]
    if with_gumbel:
        assert s0_2d is not None and s1_2d is not None
        in_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        args.extend([s0_2d, s1_2d])
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.int32),
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
            ]
        )
        out_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        scratch_shapes.extend(
            [
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.int32),
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
            ]
        )

    grid = (num_m, num_v) if is_2d else (num_m, num_v, num_k)
    dim_sem = (
        ("parallel", "arbitrary") if is_2d else ("parallel", "arbitrary", "arbitrary")
    )

    def _dt_tag(dt: DTypeLike) -> str:
        return "f32" if jnp.dtype(dt) == jnp.float32 else "bf16"

    dtype_tag = (
        f"_x{_dt_tag(x.dtype)}_w{_dt_tag(weight.dtype)}_o{_dt_tag(out_dtype)}"
        if (
            jnp.dtype(x.dtype) == jnp.float32
            or jnp.dtype(weight.dtype) == jnp.float32
            or jnp.dtype(out_dtype) == jnp.float32
        )
        else ""
    )
    outs = pl.pallas_call(
        _kernel,
        out_shape=out_shapes,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_limit,
        ),
        name=(
            f"flash_nucleus_{'2d' if is_2d else '3d'}"
            f"_{'wt' if weight_transposed else 'vh'}"
            f"_bm{eff_bm}_bv{eff_bv}_bk{eff_bk}_kl{k_lane}_g{int(with_gumbel)}"
            f"{dtype_tag}"
        ),
    )(*args)

    m_s = outs[0][:batch_size, 0]
    l_s = outs[1][:batch_size, 0]
    th_s = outs[2][:batch_size, 0]
    cv_s = outs[3][:batch_size]
    ci_raw = outs[4][:batch_size]
    ci_s = (
        ci_raw
        if with_gumbel
        else jnp.where(ci_raw >= 0, ci_raw + vstart_s, jnp.int32(-1))
    )
    # Exact lowest global token ID achieving m_s from slot-0 lane maxima.
    gid_s = jnp.min(
        jnp.where(
            (cv_s[:, :LANE_WIDTH] == m_s[:, None]) & (ci_s[:, :LANE_WIDTH] >= 0),
            ci_s[:, :LANE_WIDTH],
            jnp.int32(INT32_MAX),
        ),
        axis=-1,
    )
    if with_gumbel:
        gv_s = outs[5][:batch_size, 0]
        gi_s = outs[6][:batch_size, 0]
        gz_s = outs[7][:batch_size, 0]
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
        gz_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s, gz_s

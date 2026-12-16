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
"""Opt-in 0-ULP Pallas kernels for the DSpark sequential Markov drafting loop.

Implements two opt-in kernels (both default OFF):

1. ``TPU_DSPARK_FUSED_MARKOV_STEP=1`` (``dspark_fused_markov_step``):
   Single double-buffered TPU Pallas TensorCore kernel per Markov step that
   streams ``w2_t [R, V_shard]`` from HBM into double-buffered VMEM tiles,
   computes ``me @ w2_t + logits_step`` (matching PyTorch's BF16 matmul
   rounding bit-for-bit), accumulates ``local_max_raw`` / lowest-index
   ``greedy_idx`` and exact Murmur3 ``_stateless_gumbel`` ``local_g_max`` /
   lowest-index ``gumbel_idx`` in Pass 1, and computes ``local_sum`` +
   single-write ``local_exp`` directly from VMEM-resident logits in Pass 2.
   Paired with pre-``lm_head`` ``[B, K, H] -> [K, B, H]`` transpose and
   deferred post-loop vectorized ``draft_probs`` finalization in ``dspark.py``,
   eliminating ``as_strided`` / ``8x DUS`` / ``copy`` layout thrashing and
   ``8x F.one_hot`` inside the sequential loop.

2. ``TPU_DSPARK_MARKOV_SMALL_AG_16=1`` (``dspark_markov_small_ag_16``):
   4-hop 16-core 3D-torus VMEM RDMA All-Gather (``4/8/16/32 KiB`` across
   intra-chip + X/Y/Z 1-hop ICI links) for ``f32[B, F] -> f32[B, 16, F]``
   (``B * F <= 1024``, exact logical TP rank order across arbitrary
   ``ep_rank_order`` and physical ``mesh_to_phys_chip`` permutations).
"""

import functools
import os
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    _lookup_int,
    normalize_mesh_to_phys_chip,
)

_ENV_FUSED_STEP = "TPU_DSPARK_FUSED_MARKOV_STEP"
_ENV_FUSED_STEP_V2 = "TPU_DSPARK_FUSED_MARKOV_V2"
_ENV_SMALL_AG_16 = "TPU_DSPARK_MARKOV_SMALL_AG_16"

_NUM_CORES_16 = 16
_NUM_CHIPS_8 = 8
_SMALL_AG_CAP_ELEMS = 8 * 128  # 1024 f32 = 4 KiB (1 VREG tile; B <= 204 at F=5)
_MARKOV_BM = 8
_MARKOV_W2_NTILE = 512

# V2 tiling constants: weight-stationary single-pass w2_t through B <= 128,
# x16-aligned rows (0 bf16_r8), maxV <= 16.0V, 0 inner fdiv.
_MARKOV_V2_BM_ALIGN = 16
_MARKOV_V2_BM_CHUNK = 128
_MARKOV_V2_NTILE = 512
_MARKOV_V2_NSUB = 256
# Pin MSUB=32 (8.0V bias tile) + single-chunk outer loop so hwLive <= 28V even at B=80..128!
_MARKOV_V2_MSUB = 32
_MARKOV_V2_MVPU = 16

# Module-level registries populated once outside torch.compile.
# Keyed by (logit_scale, use_v2) so V1 and V2 ops never collide.
_STEP_OPS: dict[tuple[float, bool], Any] = {}
_ACTIVE_STEP_V2: dict[float, bool] = {}
_SMALL_AG_OP: Any = None
_SMALL_AG_CACHE: dict[tuple[Any, ...], Any] = {}
_TORCH: Any = None


def fused_markov_step_v2_enabled() -> bool:
    """Whether ``TPU_DSPARK_FUSED_MARKOV_V2`` is on (default off)."""
    return os.environ.get(_ENV_FUSED_STEP_V2, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def fused_markov_step_enabled() -> bool:
    """Whether ``TPU_DSPARK_FUSED_MARKOV_STEP`` or ``TPU_DSPARK_FUSED_MARKOV_V2`` is on (default off)."""
    return fused_markov_step_v2_enabled() or os.environ.get(
        _ENV_FUSED_STEP, "0"
    ).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def markov_small_ag_16_enabled() -> bool:
    """Whether ``TPU_DSPARK_MARKOV_SMALL_AG_16`` is on (default off)."""
    return os.environ.get(_ENV_SMALL_AG_16, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def reset() -> None:
    """Drop cached ops (used by unit tests)."""
    global _SMALL_AG_OP, _TORCH
    _STEP_OPS.clear()
    _ACTIVE_STEP_V2.clear()
    _SMALL_AG_OP = None
    _SMALL_AG_CACHE.clear()
    _TORCH = None


# =============================================================================
# Fused Double-Buffered Pallas TC Markov Step
# =============================================================================
def _fused_markov_step_kernel(
    logits_step_ref: jax.Ref,  # [8, V_shard] f32 VMEM
    me_ref: jax.Ref,  # [8, R] bf16/f32 VMEM
    denom_ref: jax.Ref,  # [8, 1] f32 VMEM
    seed_u_ref: jax.Ref,  # [8, 1] f32 VMEM
    w2_t_hbm: jax.Ref,  # [R, V_shard] bf16/f32 HBM
    start_smem: jax.Ref,  # [1] i32 SMEM
    step_smem: jax.Ref,  # [1] i32 SMEM
    out_stats_ref: jax.Ref,  # [8, 128] f32 VMEM (cols 0..4 hold 5 stats)
    exp_out_ref: jax.Ref,  # [8, V_shard] f32 VMEM
    logits_tile: jax.Ref,  # [8, V_shard] f32 VMEM scratch
    w2_buf: jax.Ref,  # [2, R, n_tile] bf16/f32 VMEM double-buffered scratch
    dma_sem: jax.Ref,  # DMA(2,)
    *,
    logit_scale: float,
    bias_bf16_round: bool,
) -> None:
    bm = _MARKOV_BM
    v_shard = int(logits_tile.shape[1])
    n_tile = int(w2_buf.shape[2])
    n_tiles = v_shard // n_tile

    step_idx = step_smem[0]
    start_tok = start_smem[0]
    step_mix = lax.bitwise_and(
        (step_idx + jnp.int32(1)) * jnp.int32(374761393),
        jnp.int32(0x7FFFFFFF),
    )
    b_idx = pl.program_id(0)
    r0 = b_idx * bm

    # Kick off double-buffered w2_t tile 0 DMA before scalar/seed prep.
    c_w0 = pltpu.make_async_copy(
        w2_t_hbm.at[:, pl.ds(0, n_tile)],
        w2_buf.at[0],
        dma_sem.at[0],
    )
    c_w0.start()

    me_blk = me_ref[...]  # (8, R)
    denom_blk = denom_ref[...]  # (8, 1) f32
    seed_i32 = lax.bitcast_convert_type(seed_u_ref[...], jnp.int32)  # (8, 1) i32
    row_ids = r0 + lax.broadcasted_iota(jnp.int32, (bm, 1), 0)
    row_seed = lax.bitwise_xor(
        lax.bitwise_xor(seed_i32, row_ids * jnp.int32(668265261)),
        step_mix,
    )

    col_iota = lax.broadcasted_iota(jnp.int32, (bm, 128), 1)
    neg_inf = jnp.full((bm, 128), -jnp.inf, dtype=jnp.float32)
    zero_i32 = jnp.zeros((bm, 128), dtype=jnp.int32)

    def _pass1(ti, carry):
        max_raw, max_idx, g_max, g_idx = carry
        slot = ti & 1
        next_slot = slot ^ 1
        n0 = ti * n_tile

        @pl.when(ti + 1 < n_tiles)
        def _prefetch_next():
            cn = pltpu.make_async_copy(
                w2_t_hbm.at[:, pl.ds((ti + 1) * n_tile, n_tile)],
                w2_buf.at[next_slot],
                dma_sem.at[next_slot],
            )
            cn.start()

        c_cur = pltpu.make_async_copy(
            w2_t_hbm.at[:, pl.ds(n0, n_tile)],
            w2_buf.at[slot],
            dma_sem.at[slot],
        )
        c_cur.wait()

        # Split K along 64-row bf16-aligned tiles (64 % 16 == 0) so each
        # w2_buf slice is <= 16.0V (eliminates 64.0V spill at R=256, n_tile=512).
        r_dim = int(w2_buf.shape[1])
        k_step = 64 if (r_dim > 64 and r_dim % 64 == 0) else r_dim
        if k_step < r_dim:
            bias = jnp.zeros((bm, n_tile), dtype=jnp.float32)
            for k0 in range(0, r_dim, k_step):
                bias = bias + jnp.matmul(
                    me_blk[:, k0 : k0 + k_step],
                    w2_buf[slot, pl.ds(k0, k_step), :],
                    preferred_element_type=jnp.float32,
                )
        else:
            bias = jnp.matmul(me_blk, w2_buf[slot], preferred_element_type=jnp.float32)
        if bias_bf16_round:
            bias_b = bias.astype(jnp.bfloat16)
            if logit_scale != 1.0:
                bias_b = (bias_b.astype(jnp.float32) * jnp.float32(logit_scale)).astype(
                    jnp.bfloat16
                )
            bias = bias_b.astype(jnp.float32)
        elif logit_scale != 1.0:
            bias = bias * jnp.float32(logit_scale)

        for s in range(0, n_tile, 128):
            c0 = n0 + s
            loc = logits_step_ref[:, pl.ds(c0, 128)] + bias[:, s : s + 128]
            logits_tile[:, pl.ds(c0, 128)] = loc

            c_ids = col_iota + c0
            better = loc > max_raw
            max_raw = jnp.where(better, loc, max_raw)
            max_idx = jnp.where(better, c_ids, max_idx)

            g_tok = start_tok + c_ids
            h = lax.bitwise_xor(row_seed, g_tok * jnp.int32(-1640531527))
            h = (
                lax.bitwise_xor(
                    h,
                    lax.bitwise_and(
                        lax.shift_right_arithmetic(h, jnp.int32(16)),
                        jnp.int32(0xFFFF),
                    ),
                )
                * jnp.int32(-2048144789)
            )
            h = (
                lax.bitwise_xor(
                    h,
                    lax.bitwise_and(
                        lax.shift_right_arithmetic(h, jnp.int32(13)),
                        jnp.int32(0x7FFFF),
                    ),
                )
                * jnp.int32(-1028477387)
            )
            h = lax.bitwise_xor(
                h,
                lax.bitwise_and(
                    lax.shift_right_arithmetic(h, jnp.int32(16)),
                    jnp.int32(0xFFFF),
                ),
            )
            u = (
                lax.bitwise_and(h, jnp.int32(0x007FFFFF)).astype(jnp.float32)
                + jnp.float32(0.5)
            ) * jnp.float32(1.0 / 8388608.0)
            g = -jnp.log(-jnp.log(u))
            g_val = loc / denom_blk + g
            g_better = g_val > g_max
            g_max = jnp.where(g_better, g_val, g_max)
            g_idx = jnp.where(g_better, c_ids, g_idx)

        return (max_raw, max_idx, g_max, g_idx)

    max_raw_128, max_idx_128, g_max_128, g_idx_128 = lax.fori_loop(
        0, n_tiles, _pass1, (neg_inf, zero_i32, neg_inf, zero_i32)
    )

    l_max = jnp.max(max_raw_128, axis=1, keepdims=True)
    l_idx = jnp.min(
        jnp.where(max_raw_128 == l_max, max_idx_128, jnp.int32(1 << 30)),
        axis=1,
        keepdims=True,
    )
    l_g_max = jnp.max(g_max_128, axis=1, keepdims=True)
    l_g_idx = jnp.min(
        jnp.where(g_max_128 == l_g_max, g_idx_128, jnp.int32(1 << 30)),
        axis=1,
        keepdims=True,
    )

    # Pass 2 (100% VMEM reads, single HBM write of local_exp):
    l_max_s = l_max / denom_blk

    def _pass2(ci, acc):
        c_sl = pl.ds(ci * 128, 128)
        loc = logits_tile[:, c_sl]
        e_val = jnp.exp(loc / denom_blk - l_max_s)
        exp_out_ref[:, c_sl] = e_val
        return acc + e_val

    sum_128 = lax.fori_loop(
        0, v_shard // 128, _pass2, jnp.zeros((bm, 128), dtype=jnp.float32)
    )
    l_sum = jnp.sum(sum_128, axis=1, keepdims=True)

    g_greedy_f = (l_idx + start_tok).astype(jnp.float32)
    g_sample_f = (l_g_idx + start_tok).astype(jnp.float32)
    out_stats_ref[...] = jnp.concatenate(
        [
            l_max,
            g_greedy_f,
            l_sum,
            l_g_max,
            g_sample_f,
            jnp.zeros((bm, 123), dtype=jnp.float32),
        ],
        axis=1,
    )


def fused_markov_step_jax(
    logits_step: jax.Array,  # [B, V_shard] f32
    me: jax.Array,  # [B, R] bf16/f32
    w2_t: jax.Array,  # [R, V_shard] bf16/f32
    denom: jax.Array,  # [B, 1] f32
    seed_u: jax.Array,  # [B, 1] f32
    start_tok: jax.Array,  # [1] i32
    step_idx: jax.Array,  # [1] i32
    *,
    logit_scale: float = 1.0,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """Run fused Pallas Markov step -> ``(local_stats [B, 5], local_exp [B, V_shard])``."""
    b_orig, v_shard = int(logits_step.shape[0]), int(logits_step.shape[1])
    rank_dim = int(me.shape[1])
    n_tile = _MARKOV_W2_NTILE if (v_shard % _MARKOV_W2_NTILE == 0) else 128
    b_pad = ((b_orig + _MARKOV_BM - 1) // _MARKOV_BM) * _MARKOV_BM
    pad_b = b_pad - b_orig

    l_in = (
        jnp.pad(logits_step.astype(jnp.float32), ((0, pad_b), (0, 0)))
        if pad_b
        else logits_step.astype(jnp.float32)
    )
    me_in = jnp.pad(me, ((0, pad_b), (0, 0))) if pad_b else me
    d_in = (
        jnp.pad(denom.astype(jnp.float32), ((0, pad_b), (0, 0)), constant_values=1.0)
        if pad_b
        else denom.astype(jnp.float32)
    )
    u_in = (
        jnp.pad(seed_u.astype(jnp.float32), ((0, pad_b), (0, 0)), constant_values=0.5)
        if pad_b
        else seed_u.astype(jnp.float32)
    )
    bias_bf16_round = w2_t.dtype == jnp.bfloat16

    out_stats_128, out_exp_pad = pl.pallas_call(
        functools.partial(
            _fused_markov_step_kernel,
            logit_scale=float(logit_scale),
            bias_bf16_round=bias_bf16_round,
        ),
        grid=(b_pad // _MARKOV_BM,),
        in_specs=[
            pl.BlockSpec((_MARKOV_BM, v_shard), lambda i: (i, 0)),
            pl.BlockSpec((_MARKOV_BM, rank_dim), lambda i: (i, 0)),
            pl.BlockSpec((_MARKOV_BM, 1), lambda i: (i, 0)),
            pl.BlockSpec((_MARKOV_BM, 1), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=[
            pl.BlockSpec((_MARKOV_BM, 128), lambda i: (i, 0)),
            pl.BlockSpec((_MARKOV_BM, v_shard), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((b_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, v_shard), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((_MARKOV_BM, v_shard), jnp.float32),
            pltpu.VMEM((2, rank_dim, n_tile), w2_t.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="dspark_fused_markov_step",
    )(
        l_in,
        me_in,
        d_in,
        u_in,
        w2_t,
        start_tok.astype(jnp.int32).reshape(1),
        step_idx.astype(jnp.int32).reshape(1),
    )
    return out_stats_128[:b_orig, :5], out_exp_pad[:b_orig, :]


def _fused_markov_step_v2_kernel(
    logits_step_any: jax.Ref,  # [b_pad, V_shard] f32 ANY
    me_ref: jax.Ref,  # [bm, R] bf16/f32 VMEM
    denom_ref: jax.Ref,  # [bm, 1] f32 VMEM
    seed_u_ref: jax.Ref,  # [bm, 1] f32 VMEM
    w2_t_any: jax.Ref,  # [R, V_shard] bf16/f32 ANY
    start_smem: jax.Ref,  # [1] i32 SMEM
    step_smem: jax.Ref,  # [1] i32 SMEM
    out_stats_ref: jax.Ref,  # [bm, 128] f32 VMEM
    exp_out_any: jax.Ref,  # [b_pad, V_shard] f32 ANY
    logits_tile: jax.Ref,  # [bm, V_shard] f32 VMEM scratch
    w2_buf: jax.Ref,  # [2, R, n_tile] bf16/f32 VMEM scratch
    lstep_buf: jax.Ref,  # [2, bm, n_tile] f32 VMEM scratch
    exp_buf: jax.Ref,  # [2, bm, n_tile] f32 VMEM scratch
    bias_scr: jax.Ref,  # [bm, n_sub] f32 VMEM spill-stopper
    inv_denom_scr: jax.Ref,  # [bm, 1] f32 VMEM scratch (0 inner divf + 0 matmul VREG pressure)
    row_seed_scr: jax.Ref,  # [bm, 1] i32 VMEM scratch
    carry_max_raw: jax.Ref,  # [bm, 128] f32 VMEM scratch
    carry_max_idx: jax.Ref,  # [bm, 128] i32 VMEM scratch
    carry_g_max: jax.Ref,  # [bm, 128] f32 VMEM scratch
    carry_g_idx: jax.Ref,  # [bm, 128] i32 VMEM scratch
    carry_sum: jax.Ref,  # [bm, 128] f32 VMEM scratch
    w2_sem: jax.Ref,  # DMA(2,)
    lstep_sem: jax.Ref,  # DMA(2,)
    exp_sem: jax.Ref,  # DMA(2,)
    *,
    logit_scale: float,
    bias_bf16_round: bool,
) -> None:
    bm = int(me_ref.shape[0])
    r_dim = int(w2_buf.shape[1])
    v_shard = int(logits_tile.shape[1])
    n_tile = int(w2_buf.shape[2])
    n_tiles = v_shard // n_tile
    n_sub = int(bias_scr.shape[1])
    # Keep w_k tile <= 8.0V: (32, 256) f32 = 8.0V, (64, 256) bf16 = 8.0V so
    # single-chunk bias (<=32, 256) f32 (8.0V) + w_k (8.0V) + matmul (8.0V) <= 24V!
    is_f32_w = w2_buf.dtype == jnp.float32
    k_target = 32 if is_f32_w else 64
    k_step = k_target if (r_dim > k_target and r_dim % k_target == 0) else r_dim

    b_idx = pl.program_id(0)
    r0 = b_idx * bm
    m_sl_global = pl.ds(r0, bm)

    step_idx = step_smem[0]
    start_tok = start_smem[0]
    step_mix = lax.bitwise_and(
        (step_idx + jnp.int32(1)) * jnp.int32(374761393),
        jnp.int32(0x7FFFFFFF),
    )

    # Start tile 0 async DMAs for both w2_t and logits_step immediately.
    pltpu.make_async_copy(
        w2_t_any.at[:, pl.ds(0, n_tile)],
        w2_buf.at[0],
        w2_sem.at[0],
    ).start()
    pltpu.make_async_copy(
        logits_step_any.at[m_sl_global, pl.ds(0, n_tile)],
        lstep_buf.at[0],
        lstep_sem.at[0],
    ).start()

    # Precompute inv_denom = 1.0 / denom ONCE (1 arith.divf total, 0 inside loops)
    # and spill to tiny VMEM scratches so they consume 0 VREGs during MXU matmul!
    inv_denom_scr[...] = jnp.float32(1.0) / denom_ref[...]
    seed_i32_all = lax.bitcast_convert_type(seed_u_ref[...], jnp.int32)
    row_ids_all = r0 + lax.broadcasted_iota(jnp.int32, (bm, 1), 0)
    row_seed_scr[...] = lax.bitwise_xor(
        lax.bitwise_xor(seed_i32_all, row_ids_all * jnp.int32(668265261)),
        step_mix,
    )

    # Partition bm into MXU chunks (each <= 64 rows, multiple of 16 -> 0 bf16_r8,
    # bias (m_sz, 256) f32 <= 16.0V) and VPU chunks (each <= 32 rows -> 4.0V).
    m_chunks: list[tuple[int, int]] = []
    m_cur = 0
    while m_cur < bm:
        m_sz = min(_MARKOV_V2_MSUB, bm - m_cur)
        m_chunks.append((m_cur, m_sz))
        m_cur += m_sz

    vpu_chunks: list[tuple[int, int]] = []
    m_cur = 0
    while m_cur < bm:
        m_sz = min(_MARKOV_V2_MVPU, bm - m_cur)
        vpu_chunks.append((m_cur, m_sz))
        m_cur += m_sz

    # Initialize carry buffers in <= 4.0V chunks.
    for m0, m_sz in vpu_chunks:
        msl = pl.ds(m0, m_sz)
        carry_max_raw[msl, :] = jnp.full((m_sz, 128), -jnp.inf, dtype=jnp.float32)
        carry_max_idx[msl, :] = jnp.zeros((m_sz, 128), dtype=jnp.int32)
        carry_g_max[msl, :] = jnp.full((m_sz, 128), -jnp.inf, dtype=jnp.float32)
        carry_g_idx[msl, :] = jnp.zeros((m_sz, 128), dtype=jnp.int32)

    # Pass 1: single-pass Weight-Stationary w2_t + logits_step -> logits_tile + stats.
    def _pass1(ti, _):
        slot = ti & 1
        next_slot = slot ^ 1
        n0 = ti * n_tile

        @pl.when(ti + 1 < n_tiles)
        def _prefetch_next():
            n_next = pl.multiple_of((ti + 1) * n_tile, 128)
            pltpu.make_async_copy(
                w2_t_any.at[:, pl.ds(n_next, n_tile)],
                w2_buf.at[next_slot],
                w2_sem.at[next_slot],
            ).start()
            pltpu.make_async_copy(
                logits_step_any.at[m_sl_global, pl.ds(n_next, n_tile)],
                lstep_buf.at[next_slot],
                lstep_sem.at[next_slot],
            ).start()

        n0_a = pl.multiple_of(n0, 128)
        pltpu.make_async_copy(
            w2_t_any.at[:, pl.ds(n0_a, n_tile)],
            w2_buf.at[slot],
            w2_sem.at[slot],
        ).wait()
        pltpu.make_async_copy(
            logits_step_any.at[m_sl_global, pl.ds(n0_a, n_tile)],
            lstep_buf.at[slot],
            lstep_sem.at[slot],
        ).wait()

        # Process n_tile in n_sub=256 stripes with m_chunks OUTER so only ONE
        # (<=32, 256) f32 bias accumulator (<=8.0V) is live at any instant
        # (prevents B>=80 52-64V/80V spill while w2_buf[slot] stays 100% VMEM-resident!).
        for ns0 in range(0, n_tile, n_sub):
            ns_sl = pl.ds(ns0, n_sub)
            for m0, m_sz in m_chunks:
                b = jnp.zeros((m_sz, n_sub), dtype=jnp.float32)
                for k0 in range(0, r_dim, k_step):
                    w_k = w2_buf[slot, pl.ds(k0, k_step), ns_sl]
                    me_sub = me_ref[pl.ds(m0, m_sz), pl.ds(k0, k_step)]
                    b = b + jnp.matmul(
                        me_sub, w_k, preferred_element_type=jnp.float32
                    )
                if bias_bf16_round:
                    b_bf16 = b.astype(jnp.bfloat16)
                    if logit_scale != 1.0:
                        b_bf16 = (
                            b_bf16.astype(jnp.float32) * jnp.float32(logit_scale)
                        ).astype(jnp.bfloat16)
                    b = b_bf16.astype(jnp.float32)
                elif logit_scale != 1.0:
                    b = b * jnp.float32(logit_scale)
                bias_scr[pl.ds(m0, m_sz), :] = b

            # Sub-loop VPU in <= 32-row x 128-col (4.0V) tiles -> peak live VREGs <= 28V.
            for m0, m_sz in vpu_chunks:
                msl = pl.ds(m0, m_sz)
                inv_d = inv_denom_scr[msl, :]
                r_seed = row_seed_scr[msl, :]
                col_iota = lax.broadcasted_iota(jnp.int32, (m_sz, 128), 1)

                max_raw = carry_max_raw[msl, :]
                max_idx = carry_max_idx[msl, :]
                g_max = carry_g_max[msl, :]
                g_idx = carry_g_idx[msl, :]

                for s in range(0, n_sub, 128):
                    c_loc = ns0 + s
                    c_glob = pl.multiple_of(n0 + c_loc, 128)
                    loc = (
                        lstep_buf[slot, msl, pl.ds(c_loc, 128)]
                        + bias_scr[msl, pl.ds(s, 128)]
                    )
                    logits_tile[msl, pl.ds(c_glob, 128)] = loc

                    c_ids = col_iota + c_glob
                    better = loc > max_raw
                    max_raw = jnp.where(better, loc, max_raw)
                    max_idx = jnp.where(better, c_ids, max_idx)

                    g_tok = start_tok + c_ids
                    h = lax.bitwise_xor(r_seed, g_tok * jnp.int32(-1640531527))
                    h = (
                        lax.bitwise_xor(
                            h,
                            lax.bitwise_and(
                                lax.shift_right_arithmetic(h, jnp.int32(16)),
                                jnp.int32(0xFFFF),
                            ),
                        )
                        * jnp.int32(-2048144789)
                    )
                    h = (
                        lax.bitwise_xor(
                            h,
                            lax.bitwise_and(
                                lax.shift_right_arithmetic(h, jnp.int32(13)),
                                jnp.int32(0x7FFFF),
                            ),
                        )
                        * jnp.int32(-1028477387)
                    )
                    h = lax.bitwise_xor(
                        h,
                        lax.bitwise_and(
                            lax.shift_right_arithmetic(h, jnp.int32(16)),
                            jnp.int32(0xFFFF),
                        ),
                    )
                    u = (
                        lax.bitwise_and(h, jnp.int32(0x007FFFFF)).astype(jnp.float32)
                        + jnp.float32(0.5)
                    ) * jnp.float32(1.0 / 8388608.0)
                    g = -jnp.log(-jnp.log(u))
                    g_val = loc * inv_d + g
                    g_better = g_val > g_max
                    g_max = jnp.where(g_better, g_val, g_max)
                    g_idx = jnp.where(g_better, c_ids, g_idx)

                carry_max_raw[msl, :] = max_raw
                carry_max_idx[msl, :] = max_idx
                carry_g_max[msl, :] = g_max
                carry_g_idx[msl, :] = g_idx
        return None

    lax.fori_loop(0, n_tiles, _pass1, None)

    # Finalize row-wise max/argmax across 128 lanes in <= 4.0V chunks & init sum carry.
    l_max_list = []
    l_idx_list = []
    l_g_max_list = []
    l_g_idx_list = []
    l_max_s_list = []
    for m0, m_sz in vpu_chunks:
        msl = pl.ds(m0, m_sz)
        mr = carry_max_raw[msl, :]
        mi = carry_max_idx[msl, :]
        gm = carry_g_max[msl, :]
        gi = carry_g_idx[msl, :]
        lm = jnp.max(mr, axis=1, keepdims=True)
        li = jnp.min(
            jnp.where(mr == lm, mi, jnp.int32(1 << 30)), axis=1, keepdims=True
        )
        lgm = jnp.max(gm, axis=1, keepdims=True)
        lgi = jnp.min(
            jnp.where(gm == lgm, gi, jnp.int32(1 << 30)), axis=1, keepdims=True
        )
        l_max_list.append(lm)
        l_idx_list.append(li)
        l_g_max_list.append(lgm)
        l_g_idx_list.append(lgi)
        l_max_s_list.append(lm * inv_denom_scr[msl, :])
        carry_sum[msl, :] = jnp.zeros((m_sz, 128), dtype=jnp.float32)

    # Pass 2: 100% VMEM reads from logits_tile + double-buffered async HBM writeback.
    def _pass2(ti, _):
        slot = ti & 1
        n0 = pl.multiple_of(ti * n_tile, 128)

        @pl.when(ti >= 2)
        def _wait_prev():
            n_prev = pl.multiple_of((ti - 2) * n_tile, 128)
            pltpu.make_async_copy(
                exp_buf.at[slot],
                exp_out_any.at[m_sl_global, pl.ds(n_prev, n_tile)],
                exp_sem.at[slot],
            ).wait()

        for ci, (m0, m_sz) in enumerate(vpu_chunks):
            msl = pl.ds(m0, m_sz)
            inv_d = inv_denom_scr[msl, :]
            lm_s = l_max_s_list[ci]
            acc = carry_sum[msl, :]
            for s in range(0, n_tile, 128):
                loc = logits_tile[msl, pl.ds(pl.multiple_of(n0 + s, 128), 128)]
                e_val = jnp.exp(loc * inv_d - lm_s)
                exp_buf[slot, msl, pl.ds(s, 128)] = e_val
                acc = acc + e_val
            carry_sum[msl, :] = acc

        pltpu.make_async_copy(
            exp_buf.at[slot],
            exp_out_any.at[m_sl_global, pl.ds(n0, n_tile)],
            exp_sem.at[slot],
        ).start()
        return None

    lax.fori_loop(0, n_tiles, _pass2, None)

    # Drain final 1 or 2 in-flight exp_out writeback DMAs.
    if n_tiles >= 2:
        last_t = n_tiles - 1
        prev_t = n_tiles - 2
        pltpu.make_async_copy(
            exp_buf.at[prev_t & 1],
            exp_out_any.at[m_sl_global, pl.ds(prev_t * n_tile, n_tile)],
            exp_sem.at[prev_t & 1],
        ).wait()
        pltpu.make_async_copy(
            exp_buf.at[last_t & 1],
            exp_out_any.at[m_sl_global, pl.ds(last_t * n_tile, n_tile)],
            exp_sem.at[last_t & 1],
        ).wait()
    else:
        pltpu.make_async_copy(
            exp_buf.at[0],
            exp_out_any.at[m_sl_global, pl.ds(0, n_tile)],
            exp_sem.at[0],
        ).wait()

    # Finalize l_sum and write out_stats_ref in <= 4.0V chunks.
    for ci, (m0, m_sz) in enumerate(vpu_chunks):
        msl = pl.ds(m0, m_sz)
        l_sum = jnp.sum(carry_sum[msl, :], axis=1, keepdims=True)
        g_greedy_f = (l_idx_list[ci] + start_tok).astype(jnp.float32)
        g_sample_f = (l_g_idx_list[ci] + start_tok).astype(jnp.float32)
        out_stats_ref[msl, :] = jnp.concatenate(
            [
                l_max_list[ci],
                g_greedy_f,
                l_sum,
                l_g_max_list[ci],
                g_sample_f,
                jnp.zeros((m_sz, 123), dtype=jnp.float32),
            ],
            axis=1,
        )


def fused_markov_step_v2_jax(
    logits_step: jax.Array,  # [B, V_shard] f32
    me: jax.Array,  # [B, R] bf16/f32
    w2_t: jax.Array,  # [R, V_shard] bf16/f32
    denom: jax.Array,  # [B, 1] f32
    seed_u: jax.Array,  # [B, 1] f32
    start_tok: jax.Array,  # [1] i32
    step_idx: jax.Array,  # [1] i32
    *,
    logit_scale: float = 1.0,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """Weight-Stationary Single-Pass ``w2_t`` Markov Step V2 (drop-in ABI)."""
    b_orig, v_shard = int(logits_step.shape[0]), int(logits_step.shape[1])
    rank_dim = int(me.shape[1])
    n_tile = _MARKOV_V2_NTILE if (v_shard % _MARKOV_V2_NTILE == 0) else 128
    n_sub = _MARKOV_V2_NSUB if (n_tile % _MARKOV_V2_NSUB == 0) else 128

    if b_orig <= _MARKOV_V2_BM_CHUNK:
        b_pad = (
            (b_orig + _MARKOV_V2_BM_ALIGN - 1) // _MARKOV_V2_BM_ALIGN
        ) * _MARKOV_V2_BM_ALIGN
        bm = b_pad
    else:
        bm = _MARKOV_V2_BM_CHUNK
        b_pad = ((b_orig + bm - 1) // bm) * bm
    pad_b = b_pad - b_orig

    l_in = (
        jnp.pad(logits_step.astype(jnp.float32), ((0, pad_b), (0, 0)))
        if pad_b
        else logits_step.astype(jnp.float32)
    )
    me_in = jnp.pad(me, ((0, pad_b), (0, 0))) if pad_b else me
    d_in = (
        jnp.pad(denom.astype(jnp.float32), ((0, pad_b), (0, 0)), constant_values=1.0)
        if pad_b
        else denom.astype(jnp.float32)
    )
    u_in = (
        jnp.pad(seed_u.astype(jnp.float32), ((0, pad_b), (0, 0)), constant_values=0.5)
        if pad_b
        else seed_u.astype(jnp.float32)
    )
    bias_bf16_round = w2_t.dtype == jnp.bfloat16

    out_stats_128, out_exp_pad = pl.pallas_call(
        functools.partial(
            _fused_markov_step_v2_kernel,
            logit_scale=float(logit_scale),
            bias_bf16_round=bias_bf16_round,
        ),
        grid=(b_pad // bm,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),  # logits_step
            pl.BlockSpec((bm, rank_dim), lambda i: (i, 0)),  # me
            pl.BlockSpec((bm, 1), lambda i: (i, 0)),  # denom
            pl.BlockSpec((bm, 1), lambda i: (i, 0)),  # seed_u
            pl.BlockSpec(memory_space=pl.ANY),  # w2_t
            pl.BlockSpec(memory_space=pltpu.SMEM),  # start_tok
            pl.BlockSpec(memory_space=pltpu.SMEM),  # step_idx
        ],
        out_specs=[
            pl.BlockSpec((bm, 128), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((b_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, v_shard), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((bm, v_shard), jnp.float32),  # logits_tile
            pltpu.VMEM((2, rank_dim, n_tile), w2_t.dtype),  # w2_buf
            pltpu.VMEM((2, bm, n_tile), jnp.float32),  # lstep_buf
            pltpu.VMEM((2, bm, n_tile), jnp.float32),  # exp_buf
            pltpu.VMEM((bm, n_sub), jnp.float32),  # bias_scr (128 KiB max)
            pltpu.VMEM((bm, 1), jnp.float32),  # inv_denom_scr
            pltpu.VMEM((bm, 1), jnp.int32),  # row_seed_scr
            pltpu.VMEM((bm, 128), jnp.float32),  # carry_max_raw
            pltpu.VMEM((bm, 128), jnp.int32),  # carry_max_idx
            pltpu.VMEM((bm, 128), jnp.float32),  # carry_g_max
            pltpu.VMEM((bm, 128), jnp.int32),  # carry_g_idx
            pltpu.VMEM((bm, 128), jnp.float32),  # carry_sum
            pltpu.SemaphoreType.DMA((2,)),  # w2_sem
            pltpu.SemaphoreType.DMA((2,)),  # lstep_sem
            pltpu.SemaphoreType.DMA((2,)),  # exp_sem
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=24 * 1024 * 1024,
        ),
        interpret=interpret,
        name=f"dspark_fused_markov_step_v2_bm{bm}",
    )(
        l_in,
        me_in,
        d_in,
        u_in,
        w2_t,
        start_tok.astype(jnp.int32).reshape(1),
        step_idx.astype(jnp.int32).reshape(1),
    )
    return out_stats_128[:b_orig, :5], out_exp_pad[:b_orig, :]


def register_fused_markov_step_op(
    logit_scale: float = 1.0,
    *,
    use_v2: bool | None = None,
) -> bool:
    """Register fixed-arity ``pallas::dspark_fused_markov_step[_v2]`` outside ``torch.compile``."""
    global _TORCH
    scale_f = float(logit_scale)
    use_v2_b = fused_markov_step_v2_enabled() if use_v2 is None else bool(use_v2)
    key = (scale_f, use_v2_b)
    _ACTIVE_STEP_V2[scale_f] = use_v2_b
    if key in _STEP_OPS:
        return True
    import torch
    from torch_tpu._internal import pallas

    _TORCH = torch
    impl = fused_markov_step_v2_jax if use_v2_b else fused_markov_step_jax

    def _entry(
        logits_step: jax.Array,
        me: jax.Array,
        w2_t: jax.Array,
        denom: jax.Array,
        seed_u: jax.Array,
        start_tok: jax.Array,
        step_idx: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return impl(
            logits_step,
            me,
            w2_t,
            denom,
            seed_u,
            start_tok,
            step_idx,
            logit_scale=scale_f,
        )

    def _fake(
        logits_step: torch.Tensor,
        me: torch.Tensor,
        w2_t: torch.Tensor,
        denom: torch.Tensor,
        seed_u: torch.Tensor,
        start_tok: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del me, w2_t, denom, seed_u, start_tok, step_idx
        return (
            logits_step.new_empty((logits_step.shape[0], 5), dtype=torch.float32),
            logits_step.new_empty(logits_step.shape, dtype=torch.float32),
        )

    v_tag = "_v2" if use_v2_b else ""
    suffix = "" if scale_f == 1.0 else f"_s{abs(hash(scale_f)) % 100000}"
    op = pallas.jax_op(f"pallas::dspark_fused_markov_step{v_tag}{suffix}", _entry)
    op.register_fake(_fake)
    _STEP_OPS[key] = op
    return True


def can_use_fused_markov_step(
    logits_step: Any,
    me: Any,
    w2_t: Any,
    logit_scale: float = 1.0,
    *,
    use_v2: bool | None = None,
) -> bool:
    """Trace-safe gate for ``run_fused_markov_step`` (reads no env, imports nothing)."""
    scale_f = float(logit_scale)
    use_v2_b = _ACTIVE_STEP_V2.get(scale_f, False) if use_v2 is None else bool(use_v2)
    if not (
        (scale_f, use_v2_b) in _STEP_OPS
        and logits_step.device.type == "tpu"
        and logits_step.ndim == 2
        and me.ndim == 2
        and w2_t.ndim == 2
        and logits_step.shape[0] > 0
        and logits_step.shape[1] >= 128
        and logits_step.shape[1] % 128 == 0
        and me.shape[1] >= 128
        and me.shape[1] % 128 == 0
        and me.dtype == w2_t.dtype
        and w2_t.shape[0] == me.shape[1]
        and w2_t.shape[1] == logits_step.shape[1]
    ):
        return False
    # Guard VMEM scratch footprint against the 24 MiB vmem_limit_bytes cap so
    # small TP (large v_shard) falls back cleanly to the PyTorch path.
    b_rows, v_shard = logits_step.shape[0], logits_step.shape[1]
    rank_k = me.shape[1]
    if isinstance(b_rows, int) and isinstance(v_shard, int) and isinstance(rank_k, int):
        if use_v2_b:
            bm = min(
                _MARKOV_V2_BM_CHUNK,
                ((b_rows + _MARKOV_V2_BM_ALIGN - 1) // _MARKOV_V2_BM_ALIGN)
                * _MARKOV_V2_BM_ALIGN,
            )
            est_bytes = (
                bm * v_shard * 4
                + 4 * bm * _MARKOV_V2_NTILE * 4
                + 2 * rank_k * _MARKOV_V2_NTILE * 4
            )
        else:
            est_bytes = _MARKOV_BM * v_shard * 4 * 5
        if est_bytes > 20 * 1024 * 1024:
            return False
    return True


def run_fused_markov_step(
    logits_step: Any,
    me: Any,
    w2_t: Any,
    denom: Any,
    seed_u: Any,
    start_tok: Any,
    step_idx: Any,
    *,
    logit_scale: float = 1.0,
    use_v2: bool | None = None,
) -> tuple[Any, Any]:
    """Invoke registered ``pallas::dspark_fused_markov_step[_v2]``."""
    scale_f = float(logit_scale)
    use_v2_b = _ACTIVE_STEP_V2.get(scale_f, False) if use_v2 is None else bool(use_v2)
    op = _STEP_OPS[(scale_f, use_v2_b)]
    return op(
        logits_step.contiguous(),
        me.contiguous(),
        w2_t,
        denom.contiguous(),
        seed_u.contiguous(),
        start_tok,
        step_idx,
    )


# =============================================================================
# Tiny 4-Hop 16-Core 3D-Torus VMEM RDMA All-Gather
# =============================================================================
def _markov_small_ag_16_kernel(
    x_ref: jax.Ref,  # (1, 8, 128) f32 VMEM
    out_ref: jax.Ref,  # (16, 8, 128) f32 VMEM (indexed by physical slot 2*chip + bit)
    send_sem: jax.Ref,  # DMA(4,)
    recv_sem: jax.Ref,  # DMA(4,)
    *,
    axis_name: str,
    mesh_to_phys_chip: tuple[int, ...] | None,
) -> None:
    me = lax.axis_index(axis_name)
    bit = me & 1
    partner = me + 1 - 2 * bit
    logical = pl.DeviceIdType.LOGICAL

    if mesh_to_phys_chip is None:
        chip = me >> 1
        nb0 = (chip ^ 1) * 2 + bit
        nb1 = (chip ^ 2) * 2 + bit
        nb2 = (chip ^ 4) * 2 + bit
    else:
        inv_m2p = [0] * _NUM_CHIPS_8
        for mc, pc in enumerate(mesh_to_phys_chip):
            inv_m2p[pc] = mc
        inv_m2p_t = tuple(inv_m2p)
        chip = _lookup_int(mesh_to_phys_chip, me >> 1)
        nb0 = _lookup_int(inv_m2p_t, chip ^ 1) * 2 + bit
        nb1 = _lookup_int(inv_m2p_t, chip ^ 2) * 2 + bit
        nb2 = _lookup_int(inv_m2p_t, chip ^ 4) * 2 + bit

    my_slot = chip * 2 + bit
    out_ref[my_slot, :, :] = x_ref[0, :, :]

    # Barrier across all 4 direct hypercube neighbors so every target peer's
    # out_ref VMEM allocation is live before remote RDMA writes begin.
    bsem = pltpu.get_barrier_semaphore()
    for peer in (partner, nb0, nb1, nb2):
        pl.semaphore_signal(bsem, 1, device_id=peer, device_id_type=logical)
    pl.semaphore_wait(bsem, 4)

    # Stage 0 (intra-chip, 4 KiB): swap bit 0 <-> bit 1 on same chip.
    s0 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(my_slot, 1)],
        dst_ref=out_ref.at[pl.ds(my_slot, 1)],
        send_sem=send_sem.at[0],
        recv_sem=recv_sem.at[0],
        device_id=partner,
        device_id_type=logical,
    )
    s0.start()
    s0.wait_send()
    s0.wait_recv()

    # Stage 1 (X-axis, 8 KiB): own chip [2*chip : 2*chip + 2].
    b1 = chip * 2
    s1 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(b1, 2)],
        dst_ref=out_ref.at[pl.ds(b1, 2)],
        send_sem=send_sem.at[1],
        recv_sem=recv_sem.at[1],
        device_id=nb0,
        device_id_type=logical,
    )
    s1.start()
    s1.wait_send()
    s1.wait_recv()

    # Stage 2 (Y-axis, 16 KiB): X-pair [(chip & ~1)*2 : +4].
    b2 = (chip & ~1) * 2
    s2 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(b2, 4)],
        dst_ref=out_ref.at[pl.ds(b2, 4)],
        send_sem=send_sem.at[2],
        recv_sem=recv_sem.at[2],
        device_id=nb1,
        device_id_type=logical,
    )
    s2.start()
    s2.wait_send()
    s2.wait_recv()

    # Stage 3 (Z-axis, 32 KiB): XY-plane [(chip & ~3)*2 : +8].
    b3 = (chip & ~3) * 2
    s3 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(b3, 8)],
        dst_ref=out_ref.at[pl.ds(b3, 8)],
        send_sem=send_sem.at[3],
        recv_sem=recv_sem.at[3],
        device_id=nb2,
        device_id_type=logical,
    )
    s3.start()
    s3.wait_send()
    s3.wait_recv()


def markov_small_ag_16_local(
    local_stats: jax.Array,  # [B, F] f32 (B * F <= 1024)
    *,
    axis_name: str,
    order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    interpret: Any = False,
) -> jax.Array:
    """4-hop 16-core VMEM All-Gather ``f32[B, F] -> f32[B, 16, F]`` in logical TP order."""
    b, f = int(local_stats.shape[0]), int(local_stats.shape[1])
    flat_n = b * f
    if flat_n > _SMALL_AG_CAP_ELEMS:
        raise ValueError(
            f"dspark_markov_small_ag_16 requires B*F <= {_SMALL_AG_CAP_ELEMS}, "
            f"got {b}*{f}={flat_n}"
        )
    m2p_norm = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS_8)
    m2p_tbl = tuple(range(_NUM_CHIPS_8)) if m2p_norm is None else m2p_norm
    gather_phys_idx = [0] * _NUM_CORES_16
    for m, logical_r in enumerate(order):
        gather_phys_idx[int(logical_r)] = m2p_tbl[m // 2] * 2 + (m & 1)

    flat = local_stats.astype(jnp.float32).reshape(flat_n)
    pad_n = _SMALL_AG_CAP_ELEMS - flat_n
    padded = (jnp.pad(flat, (0, pad_n)) if pad_n else flat).reshape(1, 8, 128)

    raw = pl.pallas_call(
        functools.partial(
            _markov_small_ag_16_kernel,
            axis_name=axis_name,
            mesh_to_phys_chip=m2p_norm,
        ),
        out_shape=jax.ShapeDtypeStruct((_NUM_CORES_16, 8, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((4,)),
            pltpu.SemaphoreType.DMA((4,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=interpret,
        name="dspark_markov_small_ag_16",
    )(padded)

    ordered = raw[jnp.asarray(gather_phys_idx, dtype=jnp.int32)]  # (16, 8, 128)
    unpacked = ordered.reshape(_NUM_CORES_16, _SMALL_AG_CAP_ELEMS)[:, :flat_n].reshape(
        _NUM_CORES_16, b, f
    )
    return jnp.transpose(unpacked, (1, 0, 2))  # [B, 16, F]


def prebuild_markov_small_ag_16(device: Any) -> bool:
    """Pre-register ``pallas::dspark_markov_small_ag_16`` OUTSIDE ``torch.compile``."""
    global _SMALL_AG_OP, _TORCH
    if not markov_small_ag_16_enabled():
        return False
    if _SMALL_AG_OP is not None:
        return True
    if getattr(device, "type", None) != "tpu":
        return False

    import torch
    from jax.sharding import PartitionSpec as P
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.chip_topology import get_chip_topology
    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_rank_order,
        get_ep_group,
    )
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
        mesh_to_phys_chip_from_device_ids,
    )
    from vllm_torchtpu.logger import init_logger

    _TORCH = torch
    log = init_logger(__name__)
    if not torch.distributed.is_initialized():
        return False

    tp = parallel_state.get_tp_group()
    dp = parallel_state.get_dp_group()
    ep = get_ep_group()
    reason: str | None = None
    if int(dp.world_size) != 1:
        reason = f"DP world_size={dp.world_size} != 1"
    elif ep is None:
        reason = "EP group unavailable"
    elif int(tp.world_size) != _NUM_CORES_16:
        reason = f"TP world_size={tp.world_size} != 16"
    elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
        reason = "TP ranks differ from EP ranks"
    elif int(tp.world_size) != int(torch.distributed.get_world_size()):
        reason = "TP/EP group does not span world"
    else:
        topo = get_chip_topology()
        if topo is None:
            reason = "chip topology unknown"
        elif not (topo.num_chips == 8 and topo.cores_per_chip == 2):
            reason = f"topology {topo.num_chips}x{topo.cores_per_chip} != 8x2"
        else:
            chip = pltpu.get_tpu_info().chip_version
            if chip != pltpu.ChipVersion.TPU_7X:
                reason = f"chip version {chip} != TPU_7X"

    seen_reasons: list[str | None] = [None] * int(tp.world_size)
    torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
    if any(r is not None for r in seen_reasons):
        log.info("TPU_DSPARK_MARKOV_SMALL_AG_16 skipped: %s", seen_reasons)
        return False

    mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
    order = ep_rank_order()
    if mesh is None or order is None:
        return False
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    if len(ids) != _NUM_CORES_16:
        return False
    try:
        m2p = mesh_to_phys_chip_from_device_ids(ids)
    except ValueError as exc:
        log.warning(
            "TPU_DSPARK_MARKOV_SMALL_AG_16 skipped: invalid chip-paired mesh ids %s (%s)",
            ids,
            exc,
        )
        return False

    order_t = tuple(int(r) for r in order)
    cache_key = (tuple(int(r) for r in tp.ranks), order_t, ids)
    op = _SMALL_AG_CACHE.get(cache_key)
    if op is None:
        in_spec = P(EP_AXIS_NAME, None)
        out_spec = P(EP_AXIS_NAME, None, None)

        def _body(block: jax.Array) -> jax.Array:
            return markov_small_ag_16_local(
                block,
                axis_name=EP_AXIS_NAME,
                order=order_t,
                mesh_to_phys_chip=m2p,
            )

        def _fn(x: jax.Array) -> jax.Array:
            return jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=in_spec,
                out_specs=out_spec,
                check_vma=False,
            )(x)

        def _fake(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty(
                (x.shape[0], _NUM_CORES_16, x.shape[1]), dtype=torch.float32
            )

        op = sharded_jax_op(
            "pallas::dspark_markov_small_ag_16",
            _fn,
            mesh=mesh,
            input_partition_specs=(in_spec,),
            output_partition_specs=out_spec,
            fake=_fake,
        )
        _SMALL_AG_CACHE[cache_key] = op

    _SMALL_AG_OP = op
    log.info(
        "TPU_DSPARK_MARKOV_SMALL_AG_16 armed: order=%s m2p=%s cap=%d elems",
        order_t,
        m2p,
        _SMALL_AG_CAP_ELEMS,
    )
    return True


def can_use_markov_small_ag_16(local_stats: Any) -> bool:
    """Trace-safe gate for ``run_markov_small_ag_16`` (reads no env, imports nothing)."""
    return (
        _SMALL_AG_OP is not None
        and local_stats.device.type == "tpu"
        and local_stats.ndim == 2
        and local_stats.shape[0] > 0
        and local_stats.shape[1] > 0
        and int(local_stats.shape[0]) * int(local_stats.shape[1]) <= _SMALL_AG_CAP_ELEMS
    )


def run_markov_small_ag_16(local_stats: Any) -> Any:
    """Invoke registered ``pallas::dspark_markov_small_ag_16`` -> ``f32[B, 16, F]``."""
    return _SMALL_AG_OP(local_stats.float().contiguous())

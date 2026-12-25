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
"""TPU Pallas block-sparse FlashAttention prefill kernel for MiniMax-M3.1."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def pallas_prefill_sparse_attn(
    q: jax.Array,  # [T, Hq, 128] bf16 (T % 128 == 0)
    main_pool: jax.Array,  # [num_blocks, 128, Hkv, 2, 128] bf16
    block_tables_0: jax.Array,  # [MB] int32
    top_blks_128: jax.Array,  # [Hkv, num_q_tiles, 128, 128] int32 (-1 padded)
    active_blks: jax.Array,  # [Hkv, num_q_tiles, MB] int32
    num_active: jax.Array,  # [Hkv, num_q_tiles] int32
    positions: jax.Array,  # [T] int32
    kv_scales: jax.Array,  # [2] f32
    num_kv_heads: int,
    scale: float,
) -> jax.Array:
    """TPU Pallas block-sparse FlashAttention kernel for long-context prefill.

    Fetches only the active KV pages listed in `active_blks` / `num_active`
    via direct paged HBM DMA indexed through scalar-prefetched `block_tables_0`
    using double-buffered page pairs, applying causal and top-k block masking.
    """
    T, Hq, D = q.shape
    _, bs, Hkv, _, _ = main_pool.shape
    group_size = Hq // Hkv
    BQ = 128
    G_CHUNK = 2
    num_g_chunks = group_size // G_CHUNK
    num_q_tiles = T // BQ
    neg_inf = -1e30

    q_5d = (
        q.reshape((num_q_tiles, BQ, Hkv, num_g_chunks, G_CHUNK, D))
        .transpose((2, 3, 0, 4, 1, 5))
        .reshape((Hkv, num_g_chunks, num_q_tiles, G_CHUNK * BQ, D))
    )
    pos_2d = positions.reshape((num_q_tiles, BQ))
    pos_mat = jnp.broadcast_to(pos_2d[:, :, None], (num_q_tiles, BQ, 128))
    kv_s = kv_scales.astype(jnp.float32)

    def _kernel(
        act_smem,
        nact_smem,
        kvs_smem,
        bt_smem,
        q_ref,
        top_ref,
        pos_ref,
        main_pool_hbm,
        out_ref,
        kv_buf,
        sems,
    ):
        h_kv = pl.program_id(0)
        qt = pl.program_id(2)
        n_act = nact_smem[h_kv, qt]
        n_pairs = (n_act + 1) // 2
        ks = kvs_smem[0]
        vs = kvs_smem[1]

        q_mat = q_ref[0, 0, 0]  # [256, 128] bf16
        top_mat = top_ref[0, 0]  # [128, 128] int32 (-1 padded)
        q_pos = pos_ref[0]  # [128, 128] int32
        col_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
        row_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        q_pos_max = jnp.broadcast_to(jnp.max(q_pos), (128, 128))

        m_init = jnp.full((256, 128), neg_inf, dtype=jnp.float32)
        l_init = jnp.zeros((256, 128), dtype=jnp.float32)
        o_init = jnp.zeros((256, 128), dtype=jnp.float32)

        def _dma_pair(pair_idx, slot, wait: bool):
            i0 = pair_idx * 2
            i1 = jnp.minimum(i0 + 1, n_act - 1)
            pb0 = bt_smem[act_smem[h_kv, qt, i0]]
            pb1 = bt_smem[act_smem[h_kv, qt, i1]]
            sem = sems.at[slot]
            cp0 = pltpu.make_async_copy(main_pool_hbm.at[pb0], kv_buf.at[slot, 0], sem)
            cp1 = pltpu.make_async_copy(main_pool_hbm.at[pb1], kv_buf.at[slot, 1], sem)
            if wait:
                cp0.wait()
                cp1.wait()
            else:
                cp0.start()
                cp1.start()

        def _unpack_kv(slot, j):
            u32_ref = kv_buf.bitcast(jnp.uint32).at[slot, j].reshape((bs * Hkv, D))
            if Hkv == 1:
                kv_u32 = u32_ref[...]
            else:
                # Mosaic requires compile-time static start indices for strided
                # slices on the tiled (8, 128) VMEM dimension.
                kv_u32 = u32_ref[pl.ds(0, 128, Hkv)]
                for h_idx in range(1, Hkv):
                    kv_u32 = jnp.where(
                        h_kv == h_idx,
                        u32_ref[pl.ds(h_idx, 128, Hkv)],
                        kv_u32,
                    )
            k_b = pltpu.bitcast(kv_u32.astype(jnp.uint16), jnp.bfloat16)
            v_b = pltpu.bitcast((kv_u32 >> 16).astype(jnp.uint16), jnp.bfloat16)
            return k_b, v_b

        def _run_pairs():
            _dma_pair(0, 0, wait=False)

            def _body(p_idx, carry):
                m_cur, l_cur, o_cur = carry
                cur_slot = p_idx & 1
                nxt_slot = (p_idx + 1) & 1

                @pl.when(p_idx + 1 < n_pairs)
                def _():
                    _dma_pair(p_idx + 1, nxt_slot, wait=False)

                _dma_pair(p_idx, cur_slot, wait=True)

                i0 = p_idx * 2
                i1 = i0 + 1
                has_1 = i1 < n_act
                lb0 = act_smem[h_kv, qt, i0]
                lb1 = act_smem[h_kv, qt, jnp.minimum(i1, n_act - 1)]

                k0, v0 = _unpack_kv(cur_slot, 0)
                k1, v1 = _unpack_kv(cur_slot, 1)
                # Zero unwritten future KV slots to avoid IEEE-754 `0.0 * NaN/Inf`.
                valid_kv0 = (lb0 * 128 + row_iota) <= q_pos_max
                valid_kv1 = has_1 & ((lb1 * 128 + row_iota) <= q_pos_max)
                k0 = jnp.where(valid_kv0, k0, jnp.bfloat16(0.0))
                v0 = jnp.where(valid_kv0, v0, jnp.bfloat16(0.0))
                k1 = jnp.where(valid_kv1, k1, jnp.bfloat16(0.0))
                v1 = jnp.where(valid_kv1, v1, jnp.bfloat16(0.0))
                k_256 = jnp.concatenate([k0, k1], axis=0)
                v_256 = jnp.concatenate([v0, v1], axis=0)

                sel0 = jnp.broadcast_to(
                    jnp.any(top_mat == lb0, axis=1, keepdims=True), (128, 128)
                )
                sel1 = jnp.broadcast_to(
                    jnp.any(top_mat == lb1, axis=1, keepdims=True), (128, 128)
                )
                m0 = sel0 & ((lb0 * 128 + col_iota) <= q_pos)
                m1 = has_1 & sel1 & ((lb1 * 128 + col_iota) <= q_pos)
                mask_128_256 = jnp.concatenate([m0, m1], axis=1)
                mask_256_256 = jnp.concatenate([mask_128_256, mask_128_256], axis=0)

                logits = jnp.matmul(
                    q_mat, k_256.T, preferred_element_type=jnp.float32
                ) * (scale * ks)
                logits = jnp.where(mask_256_256, logits, neg_inf)

                s_max = jnp.broadcast_to(
                    jnp.max(logits, axis=1, keepdims=True), (256, 128)
                )
                m_new = jnp.maximum(m_cur, s_max)
                m_new_256 = jnp.concatenate([m_new, m_new], axis=1)
                p = jnp.where(mask_256_256, jnp.exp(logits - m_new_256), 0.0)
                p_sum = jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (256, 128))
                alpha = jnp.exp(m_cur - m_new)
                l_new = alpha * l_cur + p_sum
                pv = (
                    jnp.matmul(
                        p.astype(jnp.bfloat16),
                        v_256,
                        preferred_element_type=jnp.float32,
                    )
                    * vs
                )
                o_new = alpha * o_cur + pv
                return (m_new, l_new, o_new)

            return jax.lax.fori_loop(0, n_pairs, _body, (m_init, l_init, o_init))

        _, l_fin, o_fin = jax.lax.cond(
            n_act > 0,
            lambda _: _run_pairs(),
            lambda _: (m_init, l_init, o_init),
            None,
        )
        out_ref[0, 0, 0] = (o_fin / jnp.maximum(l_fin, 1e-30)).astype(jnp.bfloat16)

    out_5d = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(
            (Hkv, num_g_chunks, num_q_tiles, G_CHUNK * BQ, D), jnp.bfloat16
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(
                    (1, 1, 1, G_CHUNK * BQ, D), lambda h, gc, qt, *_: (h, gc, qt, 0, 0)
                ),
                pl.BlockSpec((1, 1, 128, 128), lambda h, gc, qt, *_: (h, qt, 0, 0)),
                pl.BlockSpec((1, BQ, 128), lambda h, gc, qt, *_: (qt, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (1, 1, 1, G_CHUNK * BQ, D), lambda h, gc, qt, *_: (h, gc, qt, 0, 0)
            ),
            grid=(Hkv, num_g_chunks, num_q_tiles),
            scratch_shapes=[
                pltpu.VMEM((2, 2, bs, Hkv, 2, D), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            disable_bounds_checks=True,
        ),
    )(
        active_blks,
        num_active,
        kv_s,
        block_tables_0,
        q_5d,
        top_blks_128,
        pos_mat,
        main_pool,
    )
    return (
        out_5d.reshape((Hkv, num_g_chunks, num_q_tiles, G_CHUNK, BQ, D))
        .transpose((2, 4, 0, 1, 3, 5))
        .reshape((T, Hq, D))
    )

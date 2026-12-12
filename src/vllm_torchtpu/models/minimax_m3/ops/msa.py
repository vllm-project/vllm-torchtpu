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
"""Paged MSA block-sparse attention op for MiniMax-M3.1-Flash on TPU.

Updates both `main_pool` and `index_pool` directly in place (donated buffers,
no redundant dense RPA pass), selects causal top-k pages via the block-max
indexer (with `local_blocks=1`, `init_blocks=0`), and executes exact causal
attention across all sequence lengths:
- Decode / small batch (`num_tokens <= 64`): parallel JAX vmap over tokens.
- Prefill (`num_tokens >= 128`, BF16 KV on TPU): minimal Pallas block-sparse
  kernel to keep 256K evaluation fast, plus vmap for small mixed-batch tails.

Reference semantics: upstream `vllm@v0.34.0`
`vllm/models/minimax_m3/common/{indexer.py,sparse_attention.py}`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch

try:
    import torch_tpu  # noqa: F401 - attaches torch.tpu.pallas

    _HAS_TORCH_TPU = hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas")
except ImportError:
    _HAS_TORCH_TPU = False

_LOCAL_BLOCK_PRIORITY = 1e29
_INIT_BLOCK_PRIORITY = 1e30


def _token_requests(query_start_loc: jax.Array, num_tokens: int):
    num_reqs = query_start_loc.shape[0] - 1
    tokens = jnp.arange(num_tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc[1:], tokens, side="right"), 0, num_reqs - 1
    ).astype(jnp.int32)
    valid = tokens < query_start_loc[num_reqs]
    return request, valid


class _PagedPoolNHD:
    """View of vLLM-TorchTPU 5-D NHD KV pool `[pages, page, groups, pack, width]`."""

    def __init__(self, pool: jax.Array, block_tables: jax.Array, num_reqs: int):
        if pool.ndim != 5:
            raise NotImplementedError(
                f"MiniMax-M3 MSA requires a 5-D NHD KV pool, got {pool.shape}."
            )
        self.pool = pool
        self.page_tokens = pool.shape[1]
        self.tables = block_tables.reshape(num_reqs, -1)
        self.max_tokens = self.tables.shape[1] * self.page_tokens

    def slots(self, request: jax.Array, position: jax.Array) -> jax.Array:
        position = jnp.clip(position, 0, self.max_tokens - 1)
        page = self.tables[request, position // self.page_tokens]
        return page * self.page_tokens + position % self.page_tokens

    def read_blocks(self, pblks: jax.Array, head_idx: jax.Array, dim: int) -> jax.Array:
        """Gather whole pages `[..., page_tokens, dim]` by physical block id."""
        pack = self.pool.shape[3]
        return self.pool[pblks, :, head_idx // pack, head_idx % pack, :dim]

    def read_index_k_blocks(self, pblks: jax.Array, dim: int) -> jax.Array:
        """Read `index_k` blocks; unpacks escape-encoded BF16 bytes when pool is FP8."""
        slot0 = jnp.asarray(0, dtype=jnp.int32)
        if self.pool.dtype == jnp.float8_e4m3fn:
            pool_u8 = jax.lax.bitcast_convert_type(self.pool, jnp.uint8)
            pack = pool_u8.shape[3]
            b0 = pool_u8[pblks, :, 0, 0, :dim].astype(jnp.uint16)
            b1 = pool_u8[pblks, :, 1 // pack, 1 % pack, :dim].astype(jnp.uint16)
            is_esc = (b0 == 0) & (b1 != 0) & (b1 != 0x80)
            exp = jnp.where(is_esc, jnp.where(b1 <= 127, b1, b1 - 1), b0)
            sm = jnp.where(is_esc, jnp.uint16(0xFF), b1)
            u16 = ((sm & jnp.uint16(0x80)) << 8) | (exp << 7) | (sm & jnp.uint16(0x7F))
            return jax.lax.bitcast_convert_type(u16, jnp.bfloat16)
        return self.read_blocks(pblks, slot0, dim)


def _write_kv_pool(
    pool: jax.Array,
    slots: jax.Array,
    valid: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_scales: jax.Array,
) -> jax.Array:
    """Write new `k, v` `[T, Hkv, D]` directly into 5-D NHD `main_pool`."""
    num_tokens, num_kv_heads, dim = k.shape
    page_tokens = pool.shape[1]
    groups, pack, width = pool.shape[2:]
    pages = slots // page_tokens
    offsets = slots % page_tokens
    safe_pages = jnp.where(valid, pages, pool.shape[0])
    if pool.dtype == jnp.float8_e4m3fn:
        k_q = jnp.clip(k.astype(jnp.float32) / kv_scales[0], -448.0, 448.0).astype(
            pool.dtype
        )
        v_q = jnp.clip(v.astype(jnp.float32) / kv_scales[1], -448.0, 448.0).astype(
            pool.dtype
        )
        kv = jnp.stack([k_q, v_q], axis=2)
    else:
        kv = jnp.stack([k.astype(pool.dtype), v.astype(pool.dtype)], axis=2)
    kv = kv.reshape(num_tokens, 2 * num_kv_heads, dim)
    kv = jnp.pad(
        kv, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim))
    ).reshape(num_tokens, groups, pack, width)
    return pool.at[safe_pages, offsets].set(kv, mode="drop")


def _write_ik_pool(
    pool: jax.Array,
    slots: jax.Array,
    valid: jax.Array,
    index_k: jax.Array,
    num_kv_heads: int,
) -> jax.Array:
    """Store shared single-head `index_k` `[T, D]` into `index_pool`.

    Under `--kv-cache-dtype fp8`, packs normal finite BF16 values and `±0.0`
    bit-exact across the two 1-byte slots per token (excluding BF16 subnormals,
    Inf/NaN, and `-3.39e38` / `0xFF7F`), escaping `0xFF` (which TPU E4M3
    canonicalizes to `0x7F`) into the unused BF16 subnormal `(0x00, b1)` space.
    """
    num_tokens, dim = index_k.shape
    page_tokens = pool.shape[1]
    groups, pack, width = pool.shape[2:]
    pages = slots // page_tokens
    offsets = slots % page_tokens
    safe_pages = jnp.where(valid, pages, pool.shape[0])
    if pool.dtype == jnp.float8_e4m3fn:
        u16 = jax.lax.bitcast_convert_type(index_k.astype(jnp.bfloat16), jnp.uint16)
        exp = (u16 >> jnp.uint16(7)) & jnp.uint16(0xFF)
        sm = ((u16 >> jnp.uint16(8)) & jnp.uint16(0x80)) | (u16 & jnp.uint16(0x7F))
        esc = (sm == jnp.uint16(0xFF)) & (exp >= 1) & (exp <= 253)
        esc_b1 = jnp.where(exp <= 127, exp, exp + 1)
        b0 = jnp.where(esc, jnp.uint16(0), jnp.minimum(exp, jnp.uint16(254))).astype(
            jnp.uint8
        )
        b1 = jnp.where(
            esc, esc_b1, jnp.where(sm == jnp.uint16(0xFF), jnp.uint16(0xFE), sm)
        ).astype(jnp.uint8)
        kv_u8 = jnp.tile(jnp.stack([b0, b1], axis=1), (1, num_kv_heads, 1))
        kv_u8 = jnp.pad(
            kv_u8, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim))
        ).reshape(num_tokens, groups, pack, width)
        pool_u8 = jax.lax.bitcast_convert_type(pool, jnp.uint8)
        upd_u8 = pool_u8.at[safe_pages, offsets].set(kv_u8, mode="drop")
        return jax.lax.bitcast_convert_type(upd_u8, pool.dtype)
    zeros = jnp.zeros_like(index_k)
    kv = jnp.tile(jnp.stack([index_k, zeros], axis=1), (1, num_kv_heads, 1))
    kv = jnp.pad(kv, ((0, 0), (0, groups * pack - 2 * num_kv_heads), (0, width - dim)))
    kv = kv.astype(pool.dtype).reshape(num_tokens, groups, pack, width)
    return pool.at[safe_pages, offsets].set(kv, mode="drop")


def _pallas_prefill_sparse_attn_v2(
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
    """Minimal TPU Pallas block-sparse FlashAttention for long-context Prefill."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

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
    seq_pool_3d = main_pool[block_tables_0].reshape(
        (block_tables_0.shape[0], bs * Hkv * 2, D)
    )
    pos_2d = positions.reshape((num_q_tiles, BQ))
    pos_mat = jnp.broadcast_to(pos_2d[:, :, None], (num_q_tiles, BQ, 128))
    kv_s = kv_scales.astype(jnp.float32)

    def _kernel(
        act_smem,
        nact_smem,
        kvs_smem,
        q_ref,
        top_ref,
        pos_ref,
        seq_pool_hbm,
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
            lb0 = act_smem[h_kv, qt, i0]
            lb1 = act_smem[h_kv, qt, i1]
            sem = sems.at[slot]
            cp0 = pltpu.make_async_copy(seq_pool_hbm.at[lb0], kv_buf.at[slot, 0], sem)
            cp1 = pltpu.make_async_copy(seq_pool_hbm.at[lb1], kv_buf.at[slot, 1], sem)
            if wait:
                cp0.wait()
                cp1.wait()
            else:
                cp0.start()
                cp1.start()

        def _unpack_kv(slot, j):
            u32_ref = kv_buf.bitcast(jnp.uint32)
            if Hkv == 1:
                kv_u32 = u32_ref[slot, j]
            elif Hkv == 2:
                kv_u32 = jnp.where(
                    h_kv == 0,
                    u32_ref[slot, j, pl.ds(0, 128, 2)],
                    u32_ref[slot, j, pl.ds(1, 128, 2)],
                )
            else:
                kv_u32 = u32_ref[slot, j, pl.ds(h_kv, 128, Hkv)]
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
            num_scalar_prefetch=3,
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
                pltpu.VMEM((2, 2, bs * Hkv * 2, D), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            disable_bounds_checks=True,
        ),
    )(active_blks, num_active, kv_s, q_5d, top_blks_128, pos_mat, seq_pool_3d)
    return (
        out_5d.reshape((Hkv, num_g_chunks, num_q_tiles, G_CHUNK, BQ, D))
        .transpose((2, 4, 0, 1, 3, 5))
        .reshape((T, Hq, D))
    )


def _msa_paged_attention_jax(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    kv_scales: jax.Array,
    *,
    num_kv_heads: int,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    init_blocks: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unified multi-request paged MSA op (direct KV write + exact causal attention)."""
    num_tokens, num_heads, head_dim = q.shape
    group = num_heads // num_kv_heads
    num_reqs = seq_lens.shape[0]
    request, valid = _token_requests(query_start_loc, num_tokens)

    # 1. Write new (k, v) -> main_pool and index_k -> index_pool directly in place.
    pool_view = _PagedPoolNHD(main_pool, block_tables, num_reqs)
    write_slots = jnp.where(valid, pool_view.slots(request, positions), 0)
    main_pool = _write_kv_pool(main_pool, write_slots, valid, k, v, kv_scales)
    index_pool = _write_ik_pool(index_pool, write_slots, valid, index_k, num_kv_heads)

    upd_main = _PagedPoolNHD(main_pool, block_tables, num_reqs)
    upd_idx = _PagedPoolNHD(index_pool, block_tables, num_reqs)
    max_blocks = upd_idx.tables.shape[1]
    k_heads = jnp.arange(num_kv_heads, dtype=jnp.int32) * 2
    blk_arange = jnp.arange(max_blocks, dtype=jnp.int32)
    tok_in_blk = jnp.arange(block_size, dtype=jnp.int32)
    all_pos = blk_arange[:, None] * block_size + tok_in_blk[None, :]
    matmul_dtype = q.dtype
    k_sel = min(topk_blocks, max_blocks)

    def _attend_token(req, pos, iq_t, q_t, is_valid):
        cur_blk = pos // block_size
        pblks = upd_idx.tables[req]
        ik_all = upd_idx.read_index_k_blocks(pblks, head_dim).astype(matmul_dtype)
        dots = jnp.einsum(
            "hd,bsd->hbs",
            iq_t.astype(matmul_dtype),
            ik_all,
            preferred_element_type=jnp.float32,
        )
        dots = jnp.where(all_pos[None, :, :] <= pos, dots, -jnp.inf)
        scores = jnp.max(dots, axis=-1)  # [Hkv, max_blocks]

        valid_blk = blk_arange <= cur_blk
        scores = jnp.where(valid_blk[None, :], scores, -jnp.inf)
        if local_blocks > 0:
            is_local = (blk_arange >= (cur_blk - local_blocks + 1)) & valid_blk
            scores = jnp.where(is_local[None, :], _LOCAL_BLOCK_PRIORITY, scores)
        if init_blocks > 0:
            is_init = (blk_arange < init_blocks) & valid_blk
            scores = jnp.where(is_init[None, :], _INIT_BLOCK_PRIORITY, scores)

        _, top_blks = jax.lax.top_k(scores, k_sel)
        qg = q_t.astype(matmul_dtype).reshape(num_kv_heads, group, head_dim)
        main_pblks = upd_main.tables[req]

        def _attend_kv_head(h_idx, q_h, blks_h):
            sel_pos = (blks_h[:, None] * block_size + tok_in_blk[None, :]).reshape(-1)
            keep = sel_pos <= pos
            sel_pblks = main_pblks[blks_h]
            k_h = upd_main.read_blocks(sel_pblks, k_heads[h_idx], head_dim).reshape(
                -1, head_dim
            )
            v_h = upd_main.read_blocks(sel_pblks, k_heads[h_idx] + 1, head_dim).reshape(
                -1, head_dim
            )
            k_h = jnp.where(
                keep[:, None],
                (k_h.astype(jnp.float32) * kv_scales[0]).astype(matmul_dtype),
                0,
            )
            v_h = jnp.where(
                keep[:, None],
                (v_h.astype(jnp.float32) * kv_scales[1]).astype(matmul_dtype),
                0,
            )
            logits = (
                jnp.einsum("gd,sd->gs", q_h, k_h, preferred_element_type=jnp.float32)
                * scale
            )
            logits = jnp.where(keep[None, :], logits, -jnp.inf)
            probs = jax.nn.softmax(logits, axis=-1).astype(matmul_dtype)
            return jnp.einsum(
                "gs,sd->gd", probs, v_h, preferred_element_type=jnp.float32
            )

        out_h = jax.vmap(_attend_kv_head)(
            jnp.arange(num_kv_heads, dtype=jnp.int32), qg, top_blks
        )
        tok_out = out_h.reshape(num_heads, head_dim).astype(q.dtype)
        return jnp.where(is_valid, tok_out, jnp.zeros_like(tok_out))

    # 2. Decode & small-batch path: direct parallel vmap (no outer lax.cond copy).
    if num_tokens <= 64:
        out = jax.vmap(_attend_token)(request, positions, index_q, q, valid)
        return main_pool, index_pool, out

    # 3. Prefill path on TPU (BF16 KV): Pallas for >=64-token requests + vmap tails.
    can_pallas_prefill = (
        num_tokens >= 128
        and num_tokens % 128 == 0
        and block_size == 128
        and head_dim == 128
        and group % 2 == 0
        and k_sel <= 128
        and main_pool.dtype == jnp.bfloat16
        and main_pool.shape[1] == 128
        and main_pool.shape[2] == num_kv_heads
        and main_pool.shape[3] == 2
        and main_pool.shape[4] == 128
        and jax.default_backend() == "tpu"
    )
    if can_pallas_prefill:

        def _run_pallas_for_req(target_req: jax.Array) -> jax.Array:
            BQ = 128
            num_q_tiles = num_tokens // BQ
            pblks0 = upd_idx.tables[target_req]
            ik_blks = upd_idx.read_index_k_blocks(pblks0, head_dim).astype(jnp.bfloat16)
            BQ_S1 = 512 if num_tokens % 512 == 0 else BQ
            n_s1 = num_tokens // BQ_S1
            sub_per_s1 = BQ_S1 // BQ
            iq_s1 = index_q.astype(jnp.bfloat16).reshape(
                (n_s1, BQ_S1, num_kv_heads, head_dim)
            )
            pos_s1 = positions.reshape((n_s1, BQ_S1))
            tgt_s1 = (valid & (request == target_req)).reshape((n_s1, BQ_S1))

            def _stage1_chunk(_, triple):
                iqt, pt, is_tgt = triple
                raw = jnp.einsum(
                    "qhd,bsd->qhbs", iqt, ik_blks, preferred_element_type=jnp.float32
                )
                raw = jnp.where(
                    all_pos[None, None, :, :] <= pt[:, None, None, None], raw, -jnp.inf
                )
                blk_sc = jnp.max(raw, axis=-1)
                cur_b = pt // block_size
                in_v = blk_arange[None, :] <= cur_b[:, None]
                sc = jnp.where(in_v[:, None, :], blk_sc, -jnp.inf)
                if local_blocks > 0:
                    is_l = (
                        blk_arange[None, :] >= (cur_b[:, None] - local_blocks + 1)
                    ) & in_v
                    sc = jnp.where(is_l[:, None, :], _LOCAL_BLOCK_PRIORITY, sc)
                if init_blocks > 0:
                    is_i = (blk_arange[None, :] < init_blocks) & in_v
                    sc = jnp.where(is_i[:, None, :], _INIT_BLOCK_PRIORITY, sc)
                _, top_idx = jax.lax.top_k(sc, k_sel)
                top_sub = top_idx.reshape(
                    (sub_per_s1, BQ, num_kv_heads, k_sel)
                ).transpose((0, 2, 1, 3))
                cur_sub = cur_b.reshape((sub_per_s1, 1, BQ, 1))
                tgt_sub = is_tgt.reshape((sub_per_s1, 1, BQ, 1))
                top_valid = jnp.where(tgt_sub & (top_sub <= cur_sub), top_sub, -1)
                used = jnp.any(
                    top_valid[:, :, :, :, None]
                    == blk_arange[None, None, None, None, :],
                    axis=(2, 3),
                )
                skey = jnp.where(
                    used,
                    blk_arange[None, None, :],
                    max_blocks + blk_arange[None, None, :],
                )
                _, act_ord = jax.lax.sort_key_val(
                    skey,
                    jnp.broadcast_to(
                        blk_arange[None, None, :],
                        (sub_per_s1, num_kv_heads, max_blocks),
                    ),
                    dimension=-1,
                )
                n_act = jnp.sum(used.astype(jnp.int32), axis=-1)
                top_pad = jnp.pad(
                    top_valid,
                    ((0, 0), (0, 0), (0, 0), (0, 128 - k_sel)),
                    constant_values=-1,
                )
                return None, (top_pad, act_ord, n_act)

            _, (top_all, act_all, nact_all) = jax.lax.scan(
                _stage1_chunk, None, (iq_s1, pos_s1, tgt_s1)
            )
            top_blks_128 = top_all.reshape(
                (num_q_tiles, num_kv_heads, BQ, 128)
            ).transpose((1, 0, 2, 3))
            active_blks = act_all.reshape(
                (num_q_tiles, num_kv_heads, max_blocks)
            ).transpose((1, 0, 2))
            num_active = nact_all.reshape((num_q_tiles, num_kv_heads)).transpose((1, 0))
            eff_positions = jnp.where(valid & (request == target_req), positions, -1)
            return _pallas_prefill_sparse_attn_v2(
                q.astype(jnp.bfloat16),
                main_pool,
                pblks0,
                top_blks_128,
                active_blks,
                num_active,
                eff_positions,
                kv_scales,
                num_kv_heads,
                scale,
            ).astype(q.dtype)

        req_ids = jnp.arange(num_reqs, dtype=jnp.int32)
        req_counts = jnp.sum(
            valid[None, :] & (request[None, :] == req_ids[:, None]), axis=1
        ).astype(jnp.int32)
        out_init = jnp.zeros_like(q)

        def _pallas_cond(state):
            _, counts, _ = state
            return jnp.max(counts) >= 64

        def _pallas_body(state):
            o, counts, rem_mask = state
            rk = jnp.argmax(counts).astype(jnp.int32)
            mk = rem_mask & (request == rk)
            o_new = jnp.where(mk[:, None, None], _run_pallas_for_req(rk), o)
            counts_new = jnp.where(req_ids == rk, jnp.int32(0), counts)
            return (o_new, counts_new, rem_mask & ~mk)

        out_acc, _, tail_mask = jax.lax.while_loop(
            _pallas_cond, _pallas_body, (out_init, req_counts, valid)
        )

        def _run_tail_tokens(o: jax.Array) -> jax.Array:
            tail_chunk = min(num_tokens, max(num_reqs * 2, 32))

            def _tail_cond(state):
                return jnp.any(state[1])

            def _tail_body(state):
                acc, rem_mask = state
                n_rem = jnp.sum(rem_mask.astype(jnp.int32))
                idx = jnp.nonzero(rem_mask, size=tail_chunk, fill_value=0)[0]
                t_valid = jnp.arange(tail_chunk, dtype=jnp.int32) < n_rem
                t_out = jax.vmap(_attend_token)(
                    request[idx], positions[idx], index_q[idx], q[idx], t_valid
                )
                safe_idx = jnp.where(t_valid, idx, num_tokens)
                acc_new = acc.at[safe_idx].set(t_out, mode="drop")
                rem_new = rem_mask.at[safe_idx].set(False, mode="drop")
                return (acc_new, rem_new)

            return jax.lax.while_loop(_tail_cond, _tail_body, (o, tail_mask))[0]

        out = jax.lax.cond(jnp.any(tail_mask), _run_tail_tokens, lambda o: o, out_acc)
        return main_pool, index_pool, out

    # 4. Non-Pallas large-bucket fallback (CPU / FP8 KV): vectorized tile scan.
    tile_sz = 64 if num_tokens % 64 == 0 else num_tokens
    n_tiles = num_tokens // tile_sz

    def _tile_fn(_, chunk):
        return None, jax.vmap(_attend_token)(*chunk)

    chunks = jax.tree.map(
        lambda x: x.reshape((n_tiles, tile_sz, *x.shape[1:])),
        (request, positions, index_q, q, valid),
    )
    _, out_tiles = jax.lax.scan(_tile_fn, None, chunks)
    return main_pool, index_pool, out_tiles.reshape(q.shape)


if _HAS_TORCH_TPU:

    @torch.tpu.pallas.jax_op(  # pyrefly: ignore[missing-attribute]
        "pallas::minimax_m3_msa_v3", donate_argnums=(9, 10)
    )
    def _msa_paged_op(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        positions: jax.Array,
        query_start_loc: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        main_pool: jax.Array,
        index_pool: jax.Array,
        kv_scales: jax.Array,
        num_kv_heads: int,
        block_size: int,
        topk_blocks: int,
        local_blocks: int,
        init_blocks: int,
        scale: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _msa_paged_attention_jax(
            q,
            k,
            v,
            index_q,
            index_k,
            positions,
            query_start_loc,
            seq_lens,
            block_tables,
            main_pool,
            index_pool,
            kv_scales,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
            topk_blocks=topk_blocks,
            local_blocks=local_blocks,
            init_blocks=init_blocks,
            scale=scale,
        )

    @_msa_paged_op.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        main_pool: torch.Tensor,
        index_pool: torch.Tensor,
        kv_scales: torch.Tensor,
        num_kv_heads: int,
        block_size: int,
        topk_blocks: int,
        local_blocks: int,
        init_blocks: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del k, v, index_q, index_k, positions, query_start_loc, seq_lens, block_tables
        del kv_scales, num_kv_heads, block_size, topk_blocks, local_blocks, init_blocks
        del scale
        return (
            torch.empty_like(main_pool),
            torch.empty_like(index_pool),
            torch.empty_like(q),
        )

else:
    _msa_paged_op = None


def msa_paged_attention(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    kv_scales: torch.Tensor,
    num_kv_heads: int,
    block_size: int = 128,
    topk_blocks: int = 16,
    local_blocks: int = 1,
    init_blocks: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """Run MiniMax-M3.1 paged MSA attention and update both KV pools in place."""
    assert main_pool.dtype.is_floating_point, (
        f"main_pool must be floating-point, got {main_pool.dtype}"
    )
    assert index_pool.dtype.is_floating_point, (
        f"index_pool must be floating-point, got {index_pool.dtype}"
    )
    scale_f = float(q.shape[-1] ** -0.5) if scale is None else float(scale)
    if _msa_paged_op is None:
        raise RuntimeError(
            "msa_paged_attention requires torch_tpu (`pallas::minimax_m3_msa_v3`)."
        )
    new_main_pool, new_index_pool, out = _msa_paged_op(
        q,
        k,
        v,
        index_q,
        index_k,
        positions.to(torch.int32),
        query_start_loc.to(torch.int32),
        seq_lens.to(torch.int32),
        block_tables.to(torch.int32),
        main_pool,
        index_pool,
        kv_scales.to(torch.float32),
        num_kv_heads,
        block_size,
        topk_blocks,
        local_blocks,
        init_blocks,
        scale_f,
    )
    main_pool.copy_(new_main_pool)
    index_pool.copy_(new_index_pool)
    return out

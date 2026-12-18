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
"""Head-major mixed decode + long-prefill attention for TPU v6e.

Replaces the generic `RPAm` kernel on mixed batches with exactly one long prefill
(e.g. a 16-frame video request, `M=11520`) with a straight-line pipeline that has
no `lax.cond` and updates the donated `kv_cache` in place:
1. A small `[:256]` `RPAd`/`RPAm` pass covering all requests `[0, pref_idx)`
   before the long prefill (`dist_dec = [0, 0, 0]` when `use_p1 == 0`).
2. `_cond_prepare_inputs_hm_kernel` (`@pl.when(use_p1 == 0)`, free when the fast
   path is taken) followed by a fallback
   `_ragged_paged_attention_standard(..., return_raw_output=True)`
   (`dist_fb = [0, 0, 0]` when `use_p1 == 1`).
3. Head-major `k_al`/`v_al` alignment + one-pass
   `_pfx_blend_and_scatter_hm_kernel` (`@pl.when(use_p1 > 0)`, aliased in place on
   `k_al, v_al, kv_cache`) fusing the page-0 FP8 prefix unpack/blend, FP8
   quant/pack and a pipelined async page scatter.
4. `_mixed_prefill_flash_kernel` (`BQ=128, BK=1024`, 4+4 head-split ping-pong,
   BF16 `exp2`, `V_aug=[V|1]`, VALU-folded max, 2D `(M, 4096)` `o_ref`; copies
   the 5D `o_fb_raw` fallback output through when `use_p1 == 0`).
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import configs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_VMEM_BYTES = 64 * 1024 * 1024
_LOG2E = 1.4426950408889634
_NUM_LANES = 128
_MASK_VALUE = -1e30
_TRANS_B = (((1,), (1,)), ((), ()))

_BQ = 128
_BK = 1024
_MIN_MIXED_PREFILL_M = 11520
_MIN_MIXED_PREFILL_QLEN = 4096


def _is_unit_or_none_scale(scale: float | None) -> bool:
    return scale is None or float(scale) == 1.0


def _valu_fold_max_1024(s: jax.Array) -> jax.Array:
    m512 = jnp.maximum(s[:, 0:512], s[:, 512:1024])
    m256 = jnp.maximum(m512[:, 0:256], m512[:, 256:512])
    m128 = jnp.maximum(m256[:, 0:128], m256[:, 128:256])
    return jnp.max(m128, axis=1, keepdims=True)


def _valu_fold_max_512(s: jax.Array) -> jax.Array:
    m256 = jnp.maximum(s[:, 0:256], s[:, 256:512])
    m128 = jnp.maximum(m256[:, 0:128], m256[:, 128:256])
    return jnp.max(m128, axis=1, keepdims=True)


def _pack_4fp8_to_u32(
    f0: jax.Array, f1: jax.Array, f2: jax.Array, f3: jax.Array
) -> jax.Array:
    u0 = pltpu.bitcast(f0, jnp.uint8).astype(jnp.uint16).astype(jnp.uint32)
    u1 = pltpu.bitcast(f1, jnp.uint8).astype(jnp.uint16).astype(jnp.uint32)
    u2 = pltpu.bitcast(f2, jnp.uint8).astype(jnp.uint16).astype(jnp.uint32)
    u3 = pltpu.bitcast(f3, jnp.uint8).astype(jnp.uint16).astype(jnp.uint32)
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)


def _unpack_u32_to_4bf16(
    u32_arr: jax.Array, kv_dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    b0 = pltpu.bitcast(u32_arr.astype(jnp.uint16).astype(jnp.uint8), kv_dtype).astype(
        jnp.bfloat16
    )
    b1 = pltpu.bitcast(
        (u32_arr >> 8).astype(jnp.uint16).astype(jnp.uint8), kv_dtype
    ).astype(jnp.bfloat16)
    b2 = pltpu.bitcast(
        (u32_arr >> 16).astype(jnp.uint16).astype(jnp.uint8), kv_dtype
    ).astype(jnp.bfloat16)
    b3 = pltpu.bitcast(
        (u32_arr >> 24).astype(jnp.uint16).astype(jnp.uint8), kv_dtype
    ).astype(jnp.bfloat16)
    return b0, b1, b2, b3


def _cond_prepare_inputs_hm_kernel(
    meta_ref,  # SMEM [5] int32: [use_p1, q_start, q_end, kv_cache_len, kv_len]
    q_hm_hbm,  # ANY [4, 8, m_tokens, 128] bf16
    k_hm_hbm,  # ANY [4, m_tokens, 128] bf16
    v_hm_hbm,  # ANY [4, m_tokens, 128] bf16
    q_fb_hbm,  # HBM [4, m_tokens, 4, 2, 128] bf16
    kv_fb_hbm,  # HBM [m_tokens, 2, 4, 128] fp8
    q_vbuf,  # VMEM [4, 8, chunk, 128] bf16
    qo_vbuf,  # VMEM [4, chunk, 8, 128] bf16
    k_vbuf,  # VMEM [4, chunk, 128] bf16
    v_vbuf,  # VMEM [4, chunk, 128] bf16
    kvq_vbuf,  # VMEM [chunk, 2, 4, 128] fp8
    sem,  # DMA semaphore (5,)
    *,
    m_tokens: int,
    chunk: int,
    fp8_min: float,
    fp8_max: float,
) -> None:
    """Prepare batched_rpa inputs from head-major QKV ONLY when use_p1 == 0."""
    use_p1 = meta_ref[0]
    kv_dtype = kv_fb_hbm.dtype

    @pl.when(use_p1 == 0)
    def _do_prep():
        q_fb_4d = q_fb_hbm.reshape(4, m_tokens, 8, 128)
        n_chunks = m_tokens // chunk

        def _step(c, _):
            t0 = c * chunk
            cq = pltpu.make_async_copy(
                q_hm_hbm.at[:, :, pl.ds(t0, chunk), :], q_vbuf, sem.at[0]
            )
            ck = pltpu.make_async_copy(
                k_hm_hbm.at[:, pl.ds(t0, chunk), :], k_vbuf, sem.at[1]
            )
            cv = pltpu.make_async_copy(
                v_hm_hbm.at[:, pl.ds(t0, chunk), :], v_vbuf, sem.at[2]
            )
            cq.start()
            ck.start()
            cv.start()
            cq.wait()
            ck.wait()
            cv.wait()
            for h in range(4):
                qo_vbuf[h] = q_vbuf[h].swapaxes(0, 1)
            cqw = pltpu.make_async_copy(
                qo_vbuf, q_fb_4d.at[:, pl.ds(t0, chunk), :, :], sem.at[3]
            )
            kq = jnp.clip(k_vbuf[...].astype(jnp.float32), fp8_min, fp8_max).astype(
                kv_dtype
            )
            vq = jnp.clip(v_vbuf[...].astype(jnp.float32), fp8_min, fp8_max).astype(
                kv_dtype
            )
            g0 = _pack_4fp8_to_u32(kq[0], vq[0], kq[1], vq[1])
            g1 = _pack_4fp8_to_u32(kq[2], vq[2], kq[3], vq[3])
            kvq_u32 = kvq_vbuf.reshape(chunk * 8, 128).bitcast(jnp.uint32)
            kvq_u32[pl.ds(0, chunk, 2)] = g0
            kvq_u32[pl.ds(1, chunk, 2)] = g1
            ckw = pltpu.make_async_copy(
                kvq_vbuf, kv_fb_hbm.at[pl.ds(t0, chunk)], sem.at[4]
            )
            cqw.start()
            ckw.start()
            cqw.wait()
            ckw.wait()
            return 0

        lax.fori_loop(0, n_chunks, _step, 0)


def _pfx_blend_and_scatter_hm_kernel(
    meta_ref,  # SMEM [5] int32: [use_p1, q_start, q_end, kv_cache_len, kv_len]
    req_pages_ref,  # SMEM [pages_per_seq] int32
    k_h_hbm,  # HBM [4, m_kv_pad, 128] bf16 (aliased)
    v_h_hbm,  # HBM [4, m_kv_pad, 128] bf16 (aliased)
    kv_cache_hbm,  # HBM [num_pages, page_size, 2, 4, 128] fp8 (aliased)
    o_k_h_hbm,
    o_v_h_hbm,
    o_kv_cache_hbm,
    k_vbuf,  # VMEM [2, 4, page_size, 128] bf16
    v_vbuf,  # VMEM [2, 4, page_size, 128] bf16
    kvq_vbuf,  # VMEM [2, page_size, 2, 4, 128] fp8
    pfx_vbuf,  # VMEM [page_size, 2, 4, 128] fp8
    sem,  # DMA semaphore (4, 2)
    state_smem,  # SMEM [4] int32
    *,
    page_size: int,
    fp8_min: float,
    fp8_max: float,
) -> None:
    """In-place page-0 prefix unpack/blend + FP8 quant/pack + pipelined KV scatter."""
    del o_k_h_hbm, o_v_h_hbm, o_kv_cache_hbm
    use_p1 = meta_ref[0]
    kv_cache_len = meta_ref[3]
    kv_len = meta_ref[4]
    kv_dtype = kv_cache_hbm.dtype

    @pl.when(use_p1 > 0)
    def _run():
        p_end = (kv_len + page_size - 1) // page_size
        kv_out_flat = kv_cache_hbm.reshape(-1, *kv_cache_hbm.shape[2:])

        def quant_pack_page(slot):
            kq = jnp.clip(k_vbuf[slot].astype(jnp.float32), fp8_min, fp8_max).astype(
                kv_dtype
            )
            vq = jnp.clip(v_vbuf[slot].astype(jnp.float32), fp8_min, fp8_max).astype(
                kv_dtype
            )
            g0 = _pack_4fp8_to_u32(kq[0], vq[0], kq[1], vq[1])
            g1 = _pack_4fp8_to_u32(kq[2], vq[2], kq[3], vq[3])
            kvq_u32 = kvq_vbuf.at[slot].reshape(page_size * 8, 128).bitcast(jnp.uint32)
            kvq_u32[pl.ds(0, page_size, 2)] = g0
            kvq_u32[pl.ds(1, page_size, 2)] = g1

        @pl.when(p_end > 0)
        def _page0():
            p0_end = jnp.minimum(page_size, kv_len)
            sz0_new = jnp.maximum(p0_end - kv_cache_len, 0)
            ck0 = pltpu.make_async_copy(
                k_h_hbm.at[:, pl.ds(0, page_size), :], k_vbuf.at[0], sem.at[0, 0]
            )
            cv0 = pltpu.make_async_copy(
                v_h_hbm.at[:, pl.ds(0, page_size), :], v_vbuf.at[0], sem.at[1, 0]
            )
            ck0.start()
            cv0.start()

            @pl.when(kv_cache_len > 0)
            def _load_pfx():
                cp = pltpu.make_async_copy(
                    kv_cache_hbm.at[req_pages_ref[0]], pfx_vbuf, sem.at[3, 0]
                )
                cp.start()
                cp.wait()

            ck0.wait()
            cv0.wait()

            @pl.when(kv_cache_len > 0)
            def _merge_pfx():
                pfx_u32 = pfx_vbuf.reshape(page_size * 8, 128).bitcast(jnp.uint32)
                k0p, v0p, k1p, v1p = _unpack_u32_to_4bf16(
                    pfx_u32[pl.ds(0, page_size, 2)], kv_dtype
                )
                k2p, v2p, k3p, v3p = _unpack_u32_to_4bf16(
                    pfx_u32[pl.ds(1, page_size, 2)], kv_dtype
                )
                is_pfx = (
                    lax.broadcasted_iota(jnp.int32, (page_size, 128), 0) < kv_cache_len
                )
                k_vbuf[0, 0] = jnp.where(is_pfx, k0p, k_vbuf[0, 0])
                k_vbuf[0, 1] = jnp.where(is_pfx, k1p, k_vbuf[0, 1])
                k_vbuf[0, 2] = jnp.where(is_pfx, k2p, k_vbuf[0, 2])
                k_vbuf[0, 3] = jnp.where(is_pfx, k3p, k_vbuf[0, 3])
                v_vbuf[0, 0] = jnp.where(is_pfx, v0p, v_vbuf[0, 0])
                v_vbuf[0, 1] = jnp.where(is_pfx, v1p, v_vbuf[0, 1])
                v_vbuf[0, 2] = jnp.where(is_pfx, v2p, v_vbuf[0, 2])
                v_vbuf[0, 3] = jnp.where(is_pfx, v3p, v_vbuf[0, 3])
                ckw = pltpu.make_async_copy(
                    k_vbuf.at[0],
                    k_h_hbm.at[:, pl.ds(0, page_size), :],
                    sem.at[3, 0],
                )
                cvw = pltpu.make_async_copy(
                    v_vbuf.at[0],
                    v_h_hbm.at[:, pl.ds(0, page_size), :],
                    sem.at[3, 1],
                )
                ckw.start()
                cvw.start()
                ckw.wait()
                cvw.wait()

            @pl.when(sz0_new > 0)
            def _scatter0():
                quant_pack_page(0)
                dst0 = req_pages_ref[0] * page_size + kv_cache_len
                cw = pltpu.make_async_copy(
                    kvq_vbuf.at[0, pl.ds(kv_cache_len, sz0_new)],
                    kv_out_flat.at[pl.ds(dst0, sz0_new)],
                    sem.at[2, 0],
                )
                cw.start()
                cw.wait()

        n_rem = jnp.maximum(p_end - 1, 0)

        @pl.when(n_rem > 0)
        def _pages_rem():
            pltpu.make_async_copy(
                k_h_hbm.at[:, pl.ds(page_size, page_size), :],
                k_vbuf.at[0],
                sem.at[0, 0],
            ).start()
            pltpu.make_async_copy(
                v_h_hbm.at[:, pl.ds(page_size, page_size), :],
                v_vbuf.at[0],
                sem.at[1, 0],
            ).start()
            state_smem[0] = 0
            state_smem[1] = 0
            state_smem[2] = 0
            state_smem[3] = 0

            def _step(idx, _):
                slot = idx & 1
                nslot = 1 - slot
                p = 1 + idx
                sz = jnp.minimum(page_size, kv_len - p * page_size)
                dst = req_pages_ref[p] * page_size

                @pl.when(idx + 1 < n_rem)
                def _pref():
                    pn = p + 1
                    pltpu.make_async_copy(
                        k_h_hbm.at[:, pl.ds(pn * page_size, page_size), :],
                        k_vbuf.at[nslot],
                        sem.at[0, nslot],
                    ).start()
                    pltpu.make_async_copy(
                        v_h_hbm.at[:, pl.ds(pn * page_size, page_size), :],
                        v_vbuf.at[nslot],
                        sem.at[1, nslot],
                    ).start()

                pltpu.make_async_copy(
                    k_h_hbm.at[:, pl.ds(p * page_size, page_size), :],
                    k_vbuf.at[slot],
                    sem.at[0, slot],
                ).wait()
                pltpu.make_async_copy(
                    v_h_hbm.at[:, pl.ds(p * page_size, page_size), :],
                    v_vbuf.at[slot],
                    sem.at[1, slot],
                ).wait()
                prev_sz = state_smem[2 + slot]

                @pl.when(prev_sz > 0)
                def _wait_prev():
                    prev_dt = state_smem[slot]
                    pltpu.make_async_copy(
                        kvq_vbuf.at[slot, pl.ds(0, prev_sz)],
                        kv_out_flat.at[pl.ds(prev_dt, prev_sz)],
                        sem.at[2, slot],
                    ).wait()
                    state_smem[2 + slot] = 0

                quant_pack_page(slot)
                pltpu.make_async_copy(
                    kvq_vbuf.at[slot, pl.ds(0, sz)],
                    kv_out_flat.at[pl.ds(dst, sz)],
                    sem.at[2, slot],
                ).start()
                state_smem[slot] = dst
                state_smem[2 + slot] = sz
                return 0

            lax.fori_loop(0, n_rem, _step, 0)
            for sl in (0, 1):
                psz = state_smem[2 + sl]

                @pl.when(psz > 0)
                def _drain(sl=sl, psz=psz):
                    pdt = state_smem[sl]
                    pltpu.make_async_copy(
                        kvq_vbuf.at[sl, pl.ds(0, psz)],
                        kv_out_flat.at[pl.ds(pdt, psz)],
                        sem.at[2, sl],
                    ).wait()


def _mixed_prefill_flash_kernel(
    meta_ref,  # SMEM [5] int32: [use_p1, q_start, q_end, kv_cache_len, kv_len]
    q_ref,  # VMEM [1, G, bq, 128] bf16
    k_hbm,  # ANY [Hkv, m_kv_pad, 128] bf16
    v_hbm,  # ANY [Hkv, m_kv_pad, 128] bf16
    o_dec_hbm,  # ANY [Hkv, dec_slice, G * 128] bf16
    o_fb_raw_hbm,  # ANY [Hkv, m_tokens, G // 2, 2, 128] bf16 (native 5D zero-copy)
    o_ref,  # VMEM [bq, G * 128] bf16 (into 2D [m_tokens, Hkv * G * 128])
    kbuf,
    vbuf,
    sem,
    o_aux_vbuf,
    o_fb_vbuf,
    m0_sc,
    l0_sc,
    acc0_sc,
    m1_sc,
    l1_sc,
    acc1_sc,
    slot_ref,
    *,
    num_kv_heads: int,
    g_size: int,
    m_kv_pad: int,
    dec_slice: int,
    sm_scale: float,
) -> None:
    """Causal GQA FlashAttention, 4+4 head-split ping-pong, BF16 exp2, 2D o_ref."""
    h = pl.program_id(0)
    i = pl.program_id(1)
    bq = _BQ
    bk = _BK
    gh = g_size // 2
    qrh = bq * gh
    k_reps = bk // _NUM_LANES
    k_reps_h = 512 // _NUM_LANES
    nk = m_kv_pad // bk

    use_p1 = meta_ref[0] > 0
    q_start = meta_ref[1]
    q_end = meta_ref[2]
    kv_cache_len = meta_ref[3]
    kv_len = meta_ref[4]

    blk_g_start = i * bq
    blk_g_end = (i + 1) * bq
    is_active = use_p1 & (blk_g_end > q_start) & (blk_g_start < q_end)
    is_dec_only = (
        use_p1
        & jnp.logical_not(is_active)
        & (blk_g_end <= q_start)
        & (blk_g_end <= dec_slice)
    )
    is_zero_pad = use_p1 & jnp.logical_not(is_active) & jnp.logical_not(is_dec_only)

    first_i = q_start // bq
    last_i = (q_end - 1) // bq
    mask_bf16 = jnp.bfloat16(_MASK_VALUE)

    def chunk_copies(hh, blk, slot):
        return (
            pltpu.make_async_copy(
                k_hbm.at[hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
                kbuf.at[slot],
                sem.at[0, slot],
            ),
            pltpu.make_async_copy(
                v_hbm.at[hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
                vbuf.at[slot],
                sem.at[1, slot],
            ),
        )

    @pl.when(jnp.logical_not(use_p1))
    def _fallback_passthrough():
        cfb = pltpu.make_async_copy(
            o_fb_raw_hbm.at[h, pl.ds(pl.multiple_of(i * bq, bq), bq)],
            o_fb_vbuf,
            sem.at[2, 0],
        )
        cfb.start()
        cfb.wait()
        o_u32 = o_fb_vbuf.bitcast(jnp.uint32).reshape(bq * gh, 128)
        o_bf16 = pltpu.bitcast(o_u32[...], o_ref.dtype).reshape(bq, g_size, 128)
        o_ref[...] = jnp.concatenate([o_bf16[:, g, :] for g in range(g_size)], axis=1)

    @pl.when((h == 0) & (i == first_i) & is_active)
    def _first_prefetch():
        slot_ref[0] = 0
        ck, cv = chunk_copies(0, 0, 0)
        ck.start()
        cv.start()

    @pl.when(is_dec_only)
    def _copy_decode_only_tile():
        cd = pltpu.make_async_copy(
            o_dec_hbm.at[h, pl.ds(pl.multiple_of(i * bq, bq), bq), :],
            o_aux_vbuf,
            sem.at[2, 0],
        )
        cd.start()
        cd.wait()
        o_ref[...] = o_aux_vbuf[...]

    @pl.when(is_zero_pad)
    def _skip_inactive():
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)

    @pl.when(is_active)
    def _run_active():
        q_raw = (q_ref[0].astype(jnp.float32) * jnp.float32(sm_scale * _LOG2E)).astype(
            jnp.bfloat16
        )
        q0 = q_raw[:gh].reshape(qrh, 128)
        q1 = q_raw[gh:].reshape(qrh, 128)

        g_hi = jnp.minimum(blk_g_end - 1, q_end - 1)
        g_lo = jnp.maximum(blk_g_start, q_start)
        q_seq_max = kv_cache_len + (g_hi - q_start)
        q_seq_min = kv_cache_len + (g_lo - q_start)

        end_k = jnp.maximum(jnp.minimum((q_seq_max + bk) // bk, nk), 1)
        all_rows_prefill = (blk_g_start >= q_start) & (blk_g_end <= q_end)
        full_k = jnp.where(
            all_rows_prefill,
            jnp.minimum(jnp.minimum(q_seq_min, kv_len) // bk, end_k),
            0,
        )
        max_k_valid = jnp.minimum(q_seq_max + 1, kv_len)
        last_rem = max_k_valid - (end_k - 1) * bk
        tail_half_only = (end_k > full_k) & (last_rem <= 512)
        full_masked_end = jnp.where(tail_half_only, end_k - 1, end_k)

        has_ni = i < last_i
        has_nh = h + 1 < num_kv_heads
        has_next = has_ni | has_nh
        nh = jnp.where(has_ni, h, jnp.where(has_nh, h + 1, 0))

        q_local = jnp.tile(
            lax.broadcasted_iota(jnp.int32, (bq, _NUM_LANES), 0), (gh, 1)
        )
        q_seq_safe = jnp.maximum(kv_cache_len + (blk_g_start + q_local - q_start), 0)
        q_2d_1024 = jnp.tile(q_seq_safe, (1, k_reps))
        k_iota_1024 = lax.broadcasted_iota(jnp.int32, (qrh, bk), 1)
        q_2d_512 = jnp.tile(q_seq_safe, (1, k_reps_h))
        k_iota_512 = lax.broadcasted_iota(jnp.int32, (qrh, 512), 1)
        ones_v = jnp.ones((bk, 128), dtype=jnp.bfloat16)
        ones_v_512 = ones_v[:512]

        def _prefetch_for(j, nslot):
            @pl.when(j + 1 < end_k)
            def _pref_same():
                ck, cv = chunk_copies(h, j + 1, nslot)
                ck.start()
                cv.start()

            @pl.when((j + 1 == end_k) & has_next)
            def _pref_next():
                ck, cv = chunk_copies(nh, 0, nslot)
                ck.start()
                cv.start()

        def run_step(j, masked, is_first_iter):
            slot = slot_ref[0]
            nslot = 1 - slot
            _prefetch_for(j, nslot)
            ck, cv = chunk_copies(h, j, slot)
            ck.wait()
            cv.wait()

            k_tile = kbuf[slot]
            v_aug = jnp.concatenate([vbuf[slot], ones_v], axis=1)
            s0 = lax.dot_general(
                q0, k_tile, _TRANS_B, preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            s1 = lax.dot_general(
                q1, k_tile, _TRANS_B, preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            if masked:
                k_2d = j * bk + k_iota_1024
                valid = (q_2d_1024 >= k_2d) & (k_2d < kv_len)
                s0 = jnp.where(valid, s0, mask_bf16)
                s1 = jnp.where(valid, s1, mask_bf16)
            m0_cur = _valu_fold_max_1024(s0)
            if is_first_iter:
                m0_b = jnp.broadcast_to(m0_cur, (qrh, _NUM_LANES))
                p0 = jnp.exp2(s0 - jnp.tile(m0_b, (1, k_reps)))
                m0_sc[...] = m0_b
                pv0 = jnp.dot(p0, v_aug, preferred_element_type=jnp.float32)

                m1_cur = _valu_fold_max_1024(s1)
                m1_b = jnp.broadcast_to(m1_cur, (qrh, _NUM_LANES))
                p1 = jnp.exp2(s1 - jnp.tile(m1_b, (1, k_reps)))
                m1_sc[...] = m1_b
                pv1 = jnp.dot(p1, v_aug, preferred_element_type=jnp.float32)

                acc0_sc[...] = pv0[:, :128]
                l0_sc[...] = pv0[:, 128:]
                acc1_sc[...] = pv1[:, :128]
                l1_sc[...] = pv1[:, 128:]
            else:
                m0_prev = m0_sc[...]
                m0_next = jnp.maximum(m0_prev, m0_cur)
                p0 = jnp.exp2(s0 - jnp.tile(m0_next, (1, k_reps)))
                a0 = jnp.exp2(m0_prev - m0_next).astype(jnp.float32)
                m0_sc[...] = m0_next
                pv0 = jnp.dot(p0, v_aug, preferred_element_type=jnp.float32)

                m1_cur = _valu_fold_max_1024(s1)
                m1_prev = m1_sc[...]
                m1_next = jnp.maximum(m1_prev, m1_cur)
                p1 = jnp.exp2(s1 - jnp.tile(m1_next, (1, k_reps)))
                a1 = jnp.exp2(m1_prev - m1_next).astype(jnp.float32)
                m1_sc[...] = m1_next
                pv1 = jnp.dot(p1, v_aug, preferred_element_type=jnp.float32)

                acc0_sc[...] = acc0_sc[...] * a0 + pv0[:, :128]
                l0_sc[...] = l0_sc[...] * a0 + pv0[:, 128:]
                acc1_sc[...] = acc1_sc[...] * a1 + pv1[:, :128]
                l1_sc[...] = l1_sc[...] * a1 + pv1[:, 128:]
            slot_ref[0] = nslot

        def run_step_512(j, is_first_iter):
            slot = slot_ref[0]
            nslot = 1 - slot
            _prefetch_for(j, nslot)
            ck, cv = chunk_copies(h, j, slot)
            ck.wait()
            cv.wait()

            k_tile = kbuf[slot, :512]
            v_aug = jnp.concatenate([vbuf[slot, :512], ones_v_512], axis=1)
            k_2d = j * bk + k_iota_512
            valid = (q_2d_512 >= k_2d) & (k_2d < kv_len)
            s0 = jnp.where(
                valid,
                lax.dot_general(
                    q0, k_tile, _TRANS_B, preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16),
                mask_bf16,
            )
            s1 = jnp.where(
                valid,
                lax.dot_general(
                    q1, k_tile, _TRANS_B, preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16),
                mask_bf16,
            )
            m0_cur = _valu_fold_max_512(s0)
            if is_first_iter:
                m0_b = jnp.broadcast_to(m0_cur, (qrh, _NUM_LANES))
                p0 = jnp.exp2(s0 - jnp.tile(m0_b, (1, k_reps_h)))
                m0_sc[...] = m0_b
                pv0 = jnp.dot(p0, v_aug, preferred_element_type=jnp.float32)

                m1_cur = _valu_fold_max_512(s1)
                m1_b = jnp.broadcast_to(m1_cur, (qrh, _NUM_LANES))
                p1 = jnp.exp2(s1 - jnp.tile(m1_b, (1, k_reps_h)))
                m1_sc[...] = m1_b
                pv1 = jnp.dot(p1, v_aug, preferred_element_type=jnp.float32)

                acc0_sc[...] = pv0[:, :128]
                l0_sc[...] = pv0[:, 128:]
                acc1_sc[...] = pv1[:, :128]
                l1_sc[...] = pv1[:, 128:]
            else:
                m0_prev = m0_sc[...]
                m0_next = jnp.maximum(m0_prev, m0_cur)
                p0 = jnp.exp2(s0 - jnp.tile(m0_next, (1, k_reps_h)))
                a0 = jnp.exp2(m0_prev - m0_next).astype(jnp.float32)
                m0_sc[...] = m0_next
                pv0 = jnp.dot(p0, v_aug, preferred_element_type=jnp.float32)

                m1_cur = _valu_fold_max_512(s1)
                m1_prev = m1_sc[...]
                m1_next = jnp.maximum(m1_prev, m1_cur)
                p1 = jnp.exp2(s1 - jnp.tile(m1_next, (1, k_reps_h)))
                a1 = jnp.exp2(m1_prev - m1_next).astype(jnp.float32)
                m1_sc[...] = m1_next
                pv1 = jnp.dot(p1, v_aug, preferred_element_type=jnp.float32)

                acc0_sc[...] = acc0_sc[...] * a0 + pv0[:, :128]
                l0_sc[...] = l0_sc[...] * a0 + pv0[:, 128:]
                acc1_sc[...] = acc1_sc[...] * a1 + pv1[:, :128]
                l1_sc[...] = l1_sc[...] * a1 + pv1[:, 128:]
            slot_ref[0] = nslot

        @pl.when(full_k > 0)
        def _peeled_full_path():
            run_step(0, masked=False, is_first_iter=True)
            lax.fori_loop(
                1,
                full_k,
                lambda j, _: (run_step(j, masked=False, is_first_iter=False), 0)[1],
                0,
            )
            lax.fori_loop(
                full_k,
                full_masked_end,
                lambda j, _: (run_step(j, masked=True, is_first_iter=False), 0)[1],
                0,
            )

            @pl.when(tail_half_only)
            def _tail_512():
                run_step_512(end_k - 1, is_first_iter=False)

        @pl.when(full_k <= 0)
        def _masked_only_path():
            @pl.when((end_k == 1) & tail_half_only)
            def _single_512():
                run_step_512(0, is_first_iter=True)

            @pl.when(jnp.logical_not((end_k == 1) & tail_half_only))
            def _multi():
                run_step(0, masked=True, is_first_iter=True)
                lax.fori_loop(
                    1,
                    full_masked_end,
                    lambda j, _: (run_step(j, masked=True, is_first_iter=False), 0)[1],
                    0,
                )

                @pl.when(tail_half_only)
                def _tail_512_m():
                    run_step_512(end_k - 1, is_first_iter=False)

        inv_l0 = 1.0 / l0_sc[...]
        inv_l1 = 1.0 / l1_sc[...]
        o0 = (
            (acc0_sc[...] * inv_l0)
            .astype(o_ref.dtype)
            .reshape(gh, bq, 128)
            .swapaxes(0, 1)
            .reshape(bq, gh * 128)
        )
        o1 = (
            (acc1_sc[...] * inv_l1)
            .astype(o_ref.dtype)
            .reshape(gh, bq, 128)
            .swapaxes(0, 1)
            .reshape(bq, gh * 128)
        )
        o_tile = jnp.concatenate([o0, o1], axis=1)
        row_abs = blk_g_start + lax.broadcasted_iota(jnp.int32, (bq, g_size * 128), 0)
        o_tile = jnp.where(row_abs < q_end, o_tile, jnp.bfloat16(0.0))
        has_dec_mix = (blk_g_start < q_start) & (blk_g_end <= dec_slice)

        @pl.when(has_dec_mix)
        def _write_blended():
            cd = pltpu.make_async_copy(
                o_dec_hbm.at[h, pl.ds(pl.multiple_of(i * bq, bq), bq), :],
                o_aux_vbuf,
                sem.at[2, 0],
            )
            cd.start()
            cd.wait()
            o_ref[...] = jnp.where(row_abs < q_start, o_aux_vbuf[...], o_tile)

        @pl.when(jnp.logical_not(has_dec_mix))
        def _write_pure():
            o_ref[...] = o_tile


def can_use_headmajor_mixed_prefill(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    *,
    sliding_window: int | None,
    soft_cap: float | None,
    use_per_token_scale: bool,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    dynamic_k_scale: jax.Array | None,
    dynamic_v_scale: jax.Array | None,
    chunk_prefill_size: int | None,
    debug_mode: bool,
    out_dtype: jnp.dtype,
    use_causal_mask: bool,
    skip_kv_update: bool,
    kv_layout: configs.KVLayout,
    cp_group_size: int | None,
    attention_scope: configs.AttentionScope,
    return_lse: bool,
    prepared_inputs: tuple[jax.Array, jax.Array] | None,
    return_raw_output: bool,
) -> bool:
    """Return True if static shapes/configs allow the head-major mixed prefill."""
    if not envs.TPU_V6E_HEADMAJOR_MIXED_PREFILL:
        return False
    m_tokens, num_q_heads, head_dim = queries.shape
    num_kv_heads = keys.shape[1]
    page_size = kv_cache.shape[1]
    kv_hbm_stride = kv_cache.shape[2]
    kv_packing = kv_cache.shape[3]
    return (
        m_tokens >= _MIN_MIXED_PREFILL_M
        and m_tokens % _BQ == 0
        and head_dim == 128
        and num_kv_heads == 4
        and num_q_heads == 32
        and keys.shape == (m_tokens, 4, 128)
        and values.shape == (m_tokens, 4, 128)
        and page_size == 256
        and kv_hbm_stride == 2
        and kv_packing == 4
        and kv_cache.shape[4] == 128
        and kv_cache.dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2)
        and out_dtype == queries.dtype
        and queries.dtype == jnp.bfloat16
        and not skip_kv_update
        and use_causal_mask
        and sliding_window is None
        and soft_cap is None
        and not use_per_token_scale
        and _is_unit_or_none_scale(q_scale)
        and _is_unit_or_none_scale(k_scale)
        and _is_unit_or_none_scale(v_scale)
        and dynamic_k_scale is None
        and dynamic_v_scale is None
        and chunk_prefill_size is None
        and not debug_mode
        and kv_layout == configs.KVLayout.HEAD_ALONG_SUBLANE
        and cp_group_size is None
        and attention_scope == configs.AttentionScope.FULL
        and not return_lse
        and not return_raw_output
        and prepared_inputs is None
    )


def run_headmajor_mixed_prefill(
    q_hm: jax.Array,  # [4, 8, m_tokens, 128] bf16
    k_hm: jax.Array,  # [4, m_tokens, 128] bf16
    v_hm: jax.Array,  # [4, m_tokens, 128] bf16
    kv_cache: jax.Array,  # [num_pages, 256, 2, 4, 128] fp8
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    vmem_limit_bytes: int | None = None,
    decode_query_size: int = 1,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    decode_block_sizes: configs.BlockSizes | None = None,
    prefill_block_sizes: configs.BlockSizes | None = None,
    mask_invalid_v: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run head-major mixed decode + long-prefill attention -> (out_2d, kv_out)."""
    from vllm_torchtpu.kernels.experimental.batched_rpa.wrapper import (
        _ragged_paged_attention_standard,
    )

    hkv, g_size, m_tokens, d_dim = q_hm.shape
    assert hkv == 4 and g_size == 8 and d_dim == 128
    assert m_tokens >= _MIN_MIXED_PREFILL_M and m_tokens % _BQ == 0
    assert k_hm.shape == (4, m_tokens, 128) and v_hm.shape == (4, m_tokens, 128)
    assert kv_cache.shape[1:] == (256, 2, 4, 128)
    assert kv_cache.dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2)
    assert _is_unit_or_none_scale(q_scale)
    assert _is_unit_or_none_scale(k_scale)
    assert _is_unit_or_none_scale(v_scale)

    max_num_seqs = kv_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    page_size = kv_cache.shape[1]
    kv_hbm_stride = kv_cache.shape[2]
    kv_packing = kv_cache.shape[3]
    kv_dtype = kv_cache.dtype
    dec_slice = page_size
    vmem_bytes = max(int(vmem_limit_bytes or 0), _DEFAULT_VMEM_BYTES)

    logger.info(
        "Built TPU v6e head-major mixed-prefill FlashAttention "
        "(m=%d, hkv=%d, g=%d, d=%d, kv_dtype=%s, pages=%d, decode_q=%d).",
        m_tokens,
        hkv,
        g_size,
        d_dim,
        str(kv_dtype),
        kv_cache.shape[0],
        decode_query_size,
    )

    pref_idx = jnp.maximum(distribution[2] - 1, 0)
    pref_idx_safe = jnp.minimum(pref_idx, max_num_seqs - 1)
    q_start = cu_q_lens[pref_idx_safe]
    q_end = cu_q_lens[pref_idx_safe + 1]
    q_len = q_end - q_start
    kv_len = kv_lens[pref_idx_safe]
    kv_cache_len = kv_len - q_len

    use_p1_bool = (
        (distribution[2] >= 1)
        & (distribution[2] <= max_num_seqs)
        & (distribution[0] >= 0)
        & (distribution[0] <= distribution[1])
        & (distribution[1] <= distribution[2])
        & (q_start >= 0)
        & (q_start <= dec_slice)
        & (q_len >= _MIN_MIXED_PREFILL_QLEN)
        & (q_end <= m_tokens)
        & (kv_cache_len >= 0)
        & (kv_cache_len <= page_size)
    )
    use_p1_i32 = use_p1_bool.astype(jnp.int32)
    meta = jnp.array(
        [use_p1_i32, q_start, q_end, kv_cache_len, kv_len], dtype=jnp.int32
    )

    # 1. Small [:256] decode/short-prefill pass for requests [0, pref_idx)
    # (no-op if use_p1 == 0).
    dist_dec = jnp.where(
        use_p1_bool,
        jnp.array(
            [
                jnp.minimum(distribution[0], pref_idx),
                jnp.minimum(distribution[1], pref_idx),
                pref_idx,
            ],
            dtype=jnp.int32,
        ),
        jnp.zeros((3,), dtype=jnp.int32),
    )
    q_dec = (
        q_hm[:, :, :dec_slice, :]
        .transpose(2, 0, 1, 3)
        .reshape(dec_slice, hkv * g_size, d_dim)
    )
    k_dec = k_hm[:, :dec_slice, :].swapaxes(0, 1)
    v_dec = v_hm[:, :dec_slice, :].swapaxes(0, 1)
    o_dec, kv_dec = cast(
        tuple[jax.Array, jax.Array],
        _ragged_paged_attention_standard(
            q_dec,
            k_dec,
            v_dec,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist_dec,
            sm_scale=sm_scale,
            mask_value=mask_value,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_block_sizes=decode_block_sizes,
            prefill_block_sizes=prefill_block_sizes,
            vmem_limit_bytes=vmem_bytes,
            out_dtype=q_hm.dtype,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            mask_invalid_v=mask_invalid_v,
            skip_decode_case=False,
        ),
    )

    # 2. Fallback input prep; the kernel body is skipped when use_p1 == 1.
    q_info = jnp.finfo(kv_dtype)
    fp8_min, fp8_max = float(q_info.min), float(q_info.max)
    any_space = getattr(pl, "ANY", None) or pltpu.TPUMemorySpace.ANY
    prep_chunk = 256 if m_tokens % 256 == 0 else 128
    q_fb, kv_fb = pl.pallas_call(
        functools.partial(
            _cond_prepare_inputs_hm_kernel,
            m_tokens=m_tokens,
            chunk=prep_chunk,
            fp8_min=fp8_min,
            fp8_max=fp8_max,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((hkv, m_tokens, g_size // 2, 2, d_dim), q_hm.dtype),
            jax.ShapeDtypeStruct(
                (m_tokens, kv_hbm_stride, kv_packing, d_dim), kv_dtype
            ),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((hkv, g_size, prep_chunk, d_dim), q_hm.dtype),
                pltpu.VMEM((hkv, prep_chunk, g_size, d_dim), q_hm.dtype),
                pltpu.VMEM((hkv, prep_chunk, d_dim), k_hm.dtype),
                pltpu.VMEM((hkv, prep_chunk, d_dim), v_hm.dtype),
                pltpu.VMEM((prep_chunk, kv_hbm_stride, kv_packing, d_dim), kv_dtype),
                pltpu.SemaphoreType.DMA((5,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        name=f"v6e_mixed_prefill_prep_hm_m{m_tokens}",
    )(meta, q_hm, k_hm, v_hm)

    # 3. Straight-line fallback RPAm (dist_fb=[0,0,0] makes it a no-op when
    # use_p1 == 1).
    dist_fb = jnp.where(use_p1_bool, jnp.zeros((3,), dtype=jnp.int32), distribution)
    q_dummy = jnp.broadcast_to(jnp.bfloat16(0.0), (m_tokens, hkv * g_size, d_dim))
    k_dummy = jnp.broadcast_to(jnp.bfloat16(0.0), (m_tokens, hkv, d_dim))
    v_dummy = jnp.broadcast_to(jnp.bfloat16(0.0), (m_tokens, hkv, d_dim))
    o_fb_raw, kv_mid = cast(
        tuple[jax.Array, jax.Array],
        _ragged_paged_attention_standard(
            q_dummy,
            k_dummy,
            v_dummy,
            kv_dec,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist_fb,
            sm_scale=sm_scale,
            mask_value=mask_value,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_block_sizes=decode_block_sizes,
            prefill_block_sizes=prefill_block_sizes,
            vmem_limit_bytes=vmem_bytes,
            out_dtype=q_hm.dtype,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            mask_invalid_v=mask_invalid_v,
            prepared_inputs=(q_fb, kv_fb),
            return_raw_output=True,
            skip_decode_case=False,
        ),
    )

    # 4. Head-major KV alignment + one-pass in-place prefix blend & FP8 page scatter.
    m_kv_pad = ((m_tokens + page_size + _BK - 1) // _BK) * _BK
    start_idx = jnp.where(use_p1_bool, page_size + q_start - kv_cache_len, jnp.int32(0))
    k_al = lax.dynamic_slice(
        jnp.pad(
            k_hm,
            ((0, 0), (page_size, m_kv_pad + page_size - m_tokens), (0, 0)),
        ),
        (0, start_idx, 0),
        (hkv, m_kv_pad, d_dim),
    )
    v_al = lax.dynamic_slice(
        jnp.pad(
            v_hm,
            ((0, 0), (page_size, m_kv_pad + page_size - m_tokens), (0, 0)),
        ),
        (0, start_idx, 0),
        (hkv, m_kv_pad, d_dim),
    )
    req_pages = page_table[pref_idx_safe]
    k_h, v_h, kv_out = pl.pallas_call(
        functools.partial(
            _pfx_blend_and_scatter_hm_kernel,
            page_size=page_size,
            fp8_min=fp8_min,
            fp8_max=fp8_max,
        ),
        out_shape=(
            jax.ShapeDtypeStruct(k_al.shape, k_al.dtype),
            jax.ShapeDtypeStruct(v_al.shape, v_al.dtype),
            jax.ShapeDtypeStruct(kv_mid.shape, kv_dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, hkv, page_size, d_dim), k_al.dtype),
                pltpu.VMEM((2, hkv, page_size, d_dim), v_al.dtype),
                pltpu.VMEM((2, page_size, kv_hbm_stride, kv_packing, d_dim), kv_dtype),
                pltpu.VMEM((page_size, kv_hbm_stride, kv_packing, d_dim), kv_dtype),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SMEM((4,), jnp.int32),
            ],
        ),
        input_output_aliases={2: 0, 3: 1, 4: 2},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        name=f"v6e_mixed_prefill_kv_scatter_hm_m{m_tokens}",
    )(meta, req_pages, k_al, v_al, kv_mid)

    # 5. 4+4 head-split ping-pong FlashAttention directly to 2D [m_tokens, 4096].
    gh = g_size // 2
    qrh = _BQ * gh
    o_dec_h = o_dec.reshape(dec_slice, hkv, g_size * d_dim).swapaxes(0, 1)
    out_2d = pl.pallas_call(
        functools.partial(
            _mixed_prefill_flash_kernel,
            num_kv_heads=hkv,
            g_size=g_size,
            m_kv_pad=m_kv_pad,
            dec_slice=dec_slice,
            sm_scale=float(sm_scale),
        ),
        out_shape=jax.ShapeDtypeStruct((m_tokens, hkv * g_size * d_dim), q_hm.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(hkv, m_tokens // _BQ),
            in_specs=[
                pl.BlockSpec((1, g_size, _BQ, d_dim), lambda h, i, m: (h, 0, i, 0)),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ],
            out_specs=pl.BlockSpec((_BQ, g_size * d_dim), lambda h, i, m: (i, h)),
            scratch_shapes=[
                pltpu.VMEM((2, _BK, d_dim), k_h.dtype),
                pltpu.VMEM((2, _BK, d_dim), v_h.dtype),
                pltpu.SemaphoreType.DMA((3, 2)),
                pltpu.VMEM((_BQ, g_size * d_dim), q_hm.dtype),
                pltpu.VMEM((_BQ, gh, 2, d_dim), q_hm.dtype),
                pltpu.VMEM((qrh, _NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((qrh, _NUM_LANES), jnp.float32),
                pltpu.VMEM((qrh, d_dim), jnp.float32),
                pltpu.VMEM((qrh, _NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((qrh, _NUM_LANES), jnp.float32),
                pltpu.VMEM((qrh, d_dim), jnp.float32),
                pltpu.SMEM((1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        name=f"v6e_mixed_prefill_flash_hm_m{m_tokens}",
    )(meta, q_hm, k_h, v_h, o_dec_h, o_fb_raw)
    return out_2d, kv_out


def run_mixed_prefill_from_standard(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    vmem_limit_bytes: int | None,
    decode_query_size: int = 1,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run the head-major mixed prefill from standard [M, H, D] inputs."""
    m_tokens, num_q_heads, d_dim = queries.shape
    hkv = keys.shape[1]
    g_size = num_q_heads // hkv
    q_hm = queries.reshape(m_tokens, hkv, g_size, d_dim).transpose(1, 2, 0, 3)
    k_hm = keys.swapaxes(0, 1)
    v_hm = values.swapaxes(0, 1)
    out_2d, kv_out = run_headmajor_mixed_prefill(
        q_hm,
        k_hm,
        v_hm,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        vmem_limit_bytes=vmem_limit_bytes,
        decode_query_size=decode_query_size,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    return out_2d.reshape(m_tokens, num_q_heads, d_dim), kv_out

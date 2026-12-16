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
"""Pure LBHNC SEQ_ALONG_LANE FP8 KV-cache write Pallas kernel for DFlash/DSpark.

Opt-in via ``TPU_DFLASH_DIRECT_KV_WRITE=1`` (default OFF).

Replaces ``L`` (5 on Ergo-dspark) full ``sliding_window=1`` ``batched_rpa``
attention launches + ``dummy_q`` allocation + ``rpa_metadata_schedule`` during
context-KV updates with a single fused multi-layer 0-ULP Pallas scatter-write
kernel:

1. Applies each draft layer's exact static FP8 ``(k_scale, v_scale)`` (e.g.
   ``k_scale=1.0, v_scale=1024.0`` from ``TPU_DFLASH_DRAFT_V_SCALE=1024``) and
   ``[-448, 448]`` clamping matching ``quantization.quantize_kv`` bit-for-bit.
2. Packs ``[L, T, 1, 128]`` K/V into native ``SEQ_ALONG_LANE``
   ``[L, 2, 32, 4, T_pad] f8e4m3fn`` with ``+128`` trailing guard lanes so
   128-lane straddle DMAs are always strictly in-bounds.
3. Runs ONE Pallas kernel across all ``L`` donated ``kv_cache`` buffers:
   - Loads ``kv_lens``, ``cu_q``, ``page_indices``, ``distribution[2]`` into
     SMEM once.
   - Overlaps ``c_old`` (only on partial decode tiles; skipped on full
     128-token prefill tiles!) and ``c_new0`` HBM->VMEM DMAs concurrently.
   - Uses native 1-cycle dynamic-shift ``llo::VectorRotateOp`` (``pltpu.roll``)
     on bitcast ``(32, 128) u32`` tiles (<= 16 live VREGs << 64 TPU7x VREGs).
4. Pre-registers the ``torch_tpu._internal.pallas.jax_op`` handle outside
   ``torch.compile`` so compiled context-KV graphs perform zero env reads, zero
   inline imports, and zero op registrations inside TorchDynamo tracing.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)

_HEAD_DIM = 128
_KV_PACKING_FP8 = 4
_LANES = 128
_DKV_VMEM_TPAD_CAP = 2048  # <= 2.56 MiB VMEM at L=5, nkv=1 (covers all decode buckets)
_DKV_VMEM_MAX_BYTES = 4 * 1024 * 1024
_DKV_PIPE_G = 4  # 4 concurrent blocks x 5 layers = 20 DMAs in flight per ping-pong slot
_DKV_WORKLIST_CAP = 256  # flush chunk size for large prefill


def dflash_direct_kv_write_enabled() -> bool:
    """Whether ``TPU_DFLASH_DIRECT_KV_WRITE=1`` is enabled (default OFF)."""
    return os.environ.get("TPU_DFLASH_DIRECT_KV_WRITE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def dflash_direct_kv_write_v2_enabled() -> bool:
    """Whether ``TPU_DFLASH_DIRECT_KV_WRITE_V2=1`` is enabled (default OFF)."""
    return os.environ.get("TPU_DFLASH_DIRECT_KV_WRITE_V2", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _direct_kv_write_multilayer_kernel(
    *all_refs: Any,
    num_layers: int,
    max_pages_per_seq: int,
    page_size: int,
) -> None:
    """Single Pallas launch writing all ``num_layers`` SEQ_ALONG_LANE FP8 KV caches.

    Ref layout:
      - ``in_refs[0 : num_layers]``: input ``kv_cache_l`` HBM refs (aliased to outs)
      - ``in_refs[num_layers]``: ``new_kv_all_hbm`` ``[L, 2, 32, 4, T_pad] f8e4m3fn``
      - ``in_refs[num_layers + 1]``: ``kv_lens_smem`` ``[max_seqs] i32``
      - ``in_refs[num_layers + 2]``: ``cu_q_smem`` ``[max_seqs + 1] i32``
      - ``in_refs[num_layers + 3]``: ``page_idx_smem`` ``[max_seqs * max_pages] i32``
      - ``in_refs[num_layers + 4]``: ``dist_smem`` ``[3] i32`` (uses ``dist[2]``)
      - ``out_refs[0 : num_layers]``: aliased output ``kv_cache_l`` HBM refs
      - ``scratch``: ``tile_buf (2, 32, 4, 128) f8``, ``new_buf (2, 32, 4, 128) f8``,
        ``sem_ref DMA(2)``
    """
    n_in = num_layers + 5
    new_kv_all_hbm = all_refs[num_layers]
    kv_lens_smem = all_refs[num_layers + 1]
    cu_q_smem = all_refs[num_layers + 2]
    page_idx_smem = all_refs[num_layers + 3]
    dist_smem = all_refs[num_layers + 4]
    kv_out_hbms = all_refs[n_in : n_in + num_layers]
    tile_buf = all_refs[n_in + num_layers]
    new_buf = all_refs[n_in + num_layers + 1]
    sem_ref = all_refs[n_in + num_layers + 2]

    n_kv2 = int(tile_buf.shape[0])
    d4 = int(tile_buf.shape[1])
    tile_u32 = tile_buf.bitcast(jnp.uint32).reshape(n_kv2, d4, _LANES)
    new_u32 = new_buf.bitcast(jnp.uint32).reshape(n_kv2, d4, _LANES)

    n_seqs = dist_smem[2]
    lane_iota = lax.broadcasted_iota(jnp.int32, (d4, _LANES), 1)
    ps_i32 = jnp.int32(page_size)

    def _one_seq(s: jax.Array, _: None) -> None:
        q_start = cu_q_smem[s]
        q_end = cu_q_smem[s + 1]
        q_len = q_end - q_start
        kv_end = kv_lens_smem[s]
        kv_start = kv_end - q_len

        def _write_seq() -> None:
            first_blk = lax.shift_right_logical(kv_start, jnp.int32(7))
            last_blk = lax.shift_right_logical(kv_end - jnp.int32(1), jnp.int32(7))
            n_blks = last_blk - first_blk + jnp.int32(1)
            page_base = s * jnp.int32(max_pages_per_seq)

            def _one_blk(bi: jax.Array, _: None) -> None:
                blk = first_blk + bi
                blk_start = lax.shift_left(blk, jnp.int32(7))
                blk_end = blk_start + jnp.int32(_LANES)
                lo = jnp.maximum(kv_start, blk_start) - blk_start  # [0, 127]
                hi = jnp.minimum(kv_end, blk_end) - blk_start  # [1, 128]

                src_tok_lo = q_start + (jnp.maximum(kv_start, blk_start) - kv_start)
                src_blk_off = pl.multiple_of(
                    lax.bitwise_and(src_tok_lo, jnp.int32(-_LANES)), _LANES
                )
                src_lane_lo = lax.bitwise_and(src_tok_lo, jnp.int32(_LANES - 1))

                logical_p = lax.div(blk_start, ps_i32)
                in_page_off = pl.multiple_of(blk_start - logical_p * ps_i32, _LANES)
                phys_p = page_idx_smem[page_base + logical_p]

                is_full = (lo == jnp.int32(0)) & (hi == jnp.int32(_LANES))
                shift0 = lax.bitwise_and(lo - src_lane_lo, jnp.int32(_LANES - 1))
                cnt0 = jnp.minimum(hi - lo, jnp.int32(_LANES) - src_lane_lo)
                m0 = (lane_iota >= lo) & (lane_iota < lo + cnt0)
                rem = (hi - lo) - cnt0
                dst_lo1 = lo + cnt0
                shift1 = lax.bitwise_and(dst_lo1, jnp.int32(_LANES - 1))
                m1 = (lane_iota >= dst_lo1) & (lane_iota < hi)

                for li in range(num_layers):
                    kv_hbm = kv_out_hbms[li]
                    # Overlap c_old (partial decode RMW) and c_new0 DMAs concurrently.
                    c_new0 = pltpu.make_async_copy(
                        new_kv_all_hbm.at[li, :, :, :, pl.ds(src_blk_off, _LANES)],
                        new_buf,
                        sem_ref.at[1],
                    )
                    c_old = pltpu.make_async_copy(
                        kv_hbm.at[phys_p, :, :, :, pl.ds(in_page_off, _LANES)],
                        tile_buf,
                        sem_ref.at[0],
                    )
                    c_new0.start()

                    @pl.when(~is_full)
                    def _start_old() -> None:
                        c_old.start()

                    c_new0.wait()

                    @pl.when(~is_full)
                    def _wait_old() -> None:
                        c_old.wait()

                    # Process each head slab (32, 128) u32 = 4 VREGs (<= 16 live VREGs).
                    for h in range(n_kv2):
                        n0_rot = pltpu.roll(new_u32[h], shift0, axis=1)
                        tile_u32[h] = jnp.where(
                            is_full, n0_rot, jnp.where(m0, n0_rot, tile_u32[h])
                        )

                    @pl.when(rem > jnp.int32(0))
                    def _load_straddle() -> None:
                        src_blk_off1 = pl.multiple_of(
                            src_blk_off + jnp.int32(_LANES), _LANES
                        )
                        c_new1 = pltpu.make_async_copy(
                            new_kv_all_hbm.at[li, :, :, :, pl.ds(src_blk_off1, _LANES)],
                            new_buf,
                            sem_ref.at[1],
                        )
                        c_new1.start()
                        c_new1.wait()
                        for h in range(n_kv2):
                            n1_rot = pltpu.roll(new_u32[h], shift1, axis=1)
                            tile_u32[h] = jnp.where(m1, n1_rot, tile_u32[h])

                    c_wb = pltpu.make_async_copy(
                        tile_buf,
                        kv_hbm.at[phys_p, :, :, :, pl.ds(in_page_off, _LANES)],
                        sem_ref.at[0],
                    )
                    c_wb.start()
                    c_wb.wait()

                return None

            lax.fori_loop(0, n_blks, _one_blk, None)

        @pl.when((q_len > jnp.int32(0)) & (kv_start >= jnp.int32(0)))
        def _do() -> None:
            _write_seq()

        return None

    lax.fori_loop(0, n_seqs, _one_seq, None)


def _direct_kv_write_v2_kernel(
    *all_refs: Any,
    num_layers: int,
    max_pages_per_seq: int,
    page_size: int,
    new_in_vmem: bool,
    pipe_g: int,
    worklist_cap: int,
) -> None:
    """Pipelined V2 multi-layer SEQ_ALONG_LANE FP8 KV-cache scatter-write kernel.

    - Decode (``new_in_vmem=True``): keeps 4D packed ``(L, n_kv2, d4, t_pad) u32``
      ``new_kv_all`` in VMEM (zero ``c_new`` HBM DMAs, native ``(32, 128)`` loads).
    - Prefill (``new_in_vmem=False``): streams ``new_kv_all`` via ``pl.ANY`` with
      all ``L`` layers' ``c_new`` DMAs issued concurrently.
    - Dispatches batches of ``pipe_g`` blocks x ``L`` layers across 2 ping-pong
      VMEM slots with SMEM same-``(phys_p, in_page_off)`` alias detection and
      automatic serial fallback so even adversarial duplicate-page batches remain
      0-ULP bit-exact.
    """
    n_in = num_layers + 5
    new_kv_all_ref = all_refs[num_layers]
    kv_lens_smem = all_refs[num_layers + 1]
    cu_q_smem = all_refs[num_layers + 2]
    page_idx_smem = all_refs[num_layers + 3]
    dist_smem = all_refs[num_layers + 4]
    kv_out_anys = all_refs[n_in : n_in + num_layers]

    sc = all_refs[n_in + num_layers :]
    idx = 0
    tile_buf = sc[idx]
    idx += 1  # (2, G, L, n_kv2, d4, 4, 128) f8
    if not new_in_vmem:
        new_buf = sc[idx]
        idx += 1  # (L, n_kv2, d4, 4, 128) f8
        new_sem = sc[idx]
        idx += 1  # DMA(L,)
    else:
        new_buf = None
        new_sem = None
    dma_sem = sc[idx]
    idx += 1  # DMA(2, G, L)
    # SMEM worklist + writeback tracking state
    wl_phys = sc[idx]
    idx += 1
    wl_off = sc[idx]
    idx += 1
    wl_src_blk = sc[idx]
    idx += 1
    wl_lo = sc[idx]
    idx += 1
    wl_hi = sc[idx]
    idx += 1
    wl_src_lane = sc[idx]
    idx += 1
    wl_cnt = sc[idx]
    idx += 1  # (1,) i32
    wb_phys = sc[idx]
    idx += 1  # (2, G) i32
    wb_off = sc[idx]
    idx += 1  # (2, G) i32
    wb_valid = sc[idx]
    idx += 1  # (2, G) i32

    n_kv2 = int(tile_buf.shape[3])
    d4 = int(tile_buf.shape[4])
    tile_u32 = tile_buf.bitcast(jnp.uint32).reshape(
        2, pipe_g, num_layers, n_kv2, d4, _LANES
    )
    if new_in_vmem:
        # 4D (L, n_kv2, d4, t_pad) u32 in VMEM -> native (32, 128) tiling, 0 bloat.
        new_all_u32 = new_kv_all_ref
        new_u32 = None
    else:
        new_all_u32 = None
        new_u32 = new_buf.bitcast(jnp.uint32).reshape(num_layers, n_kv2, d4, _LANES)

    lane_iota = lax.broadcasted_iota(jnp.int32, (d4, _LANES), 1)
    ps_i32 = jnp.int32(page_size)
    n_seqs = dist_smem[2]
    wl_cnt[0] = jnp.int32(0)

    def _process_vpu_block(slot: Any, g_i: Any, bi_wl: Any) -> None:
        lo = wl_lo[bi_wl]
        hi = wl_hi[bi_wl]
        src_blk_off = pl.multiple_of(wl_src_blk[bi_wl], _LANES)
        src_lane_lo = wl_src_lane[bi_wl]

        is_full = (lo == jnp.int32(0)) & (hi == jnp.int32(_LANES))
        shift0 = lax.bitwise_and(lo - src_lane_lo, jnp.int32(_LANES - 1))
        cnt0 = jnp.minimum(hi - lo, jnp.int32(_LANES) - src_lane_lo)
        m0 = (lane_iota >= lo) & (lane_iota < lo + cnt0)
        rem = (hi - lo) - cnt0
        dst_lo1 = lo + cnt0
        shift1 = lax.bitwise_and(dst_lo1, jnp.int32(_LANES - 1))
        m1 = (lane_iota >= dst_lo1) & (lane_iota < hi)

        if new_in_vmem:
            assert new_all_u32 is not None
            for li in range(num_layers):
                for h in range(n_kv2):
                    n0_vec = new_all_u32[li, h, :, pl.ds(src_blk_off, _LANES)]
                    n0_rot = pltpu.roll(n0_vec, shift0, axis=1)
                    tile_u32[slot, g_i, li, h] = jnp.where(
                        is_full,
                        n0_rot,
                        jnp.where(m0, n0_rot, tile_u32[slot, g_i, li, h]),
                    )

            @pl.when(rem > jnp.int32(0))
            def _straddle_vmem() -> None:
                src_blk_off1 = pl.multiple_of(
                    src_blk_off + jnp.int32(_LANES), _LANES
                )
                for li in range(num_layers):
                    for h in range(n_kv2):
                        n1_vec = new_all_u32[li, h, :, pl.ds(src_blk_off1, _LANES)]
                        n1_rot = pltpu.roll(n1_vec, shift1, axis=1)
                        tile_u32[slot, g_i, li, h] = jnp.where(
                            m1, n1_rot, tile_u32[slot, g_i, li, h]
                        )
        else:
            assert (
                new_buf is not None
                and new_sem is not None
                and new_u32 is not None
            )
            for li in range(num_layers):
                pltpu.make_async_copy(
                    new_kv_all_ref.at[li, :, :, :, pl.ds(src_blk_off, _LANES)],
                    new_buf.at[li],
                    new_sem.at[li],
                ).start()
            for li in range(num_layers):
                pltpu.make_async_copy(
                    new_kv_all_ref.at[li, :, :, :, pl.ds(src_blk_off, _LANES)],
                    new_buf.at[li],
                    new_sem.at[li],
                ).wait()
            for li in range(num_layers):
                for h in range(n_kv2):
                    n0_rot = pltpu.roll(new_u32[li, h], shift0, axis=1)
                    tile_u32[slot, g_i, li, h] = jnp.where(
                        is_full,
                        n0_rot,
                        jnp.where(m0, n0_rot, tile_u32[slot, g_i, li, h]),
                    )

            @pl.when(rem > jnp.int32(0))
            def _straddle_hbm() -> None:
                src_blk_off1 = pl.multiple_of(
                    src_blk_off + jnp.int32(_LANES), _LANES
                )
                for li in range(num_layers):
                    pltpu.make_async_copy(
                        new_kv_all_ref.at[li, :, :, :, pl.ds(src_blk_off1, _LANES)],
                        new_buf.at[li],
                        new_sem.at[li],
                    ).start()
                for li in range(num_layers):
                    pltpu.make_async_copy(
                        new_kv_all_ref.at[li, :, :, :, pl.ds(src_blk_off1, _LANES)],
                        new_buf.at[li],
                        new_sem.at[li],
                    ).wait()
                for li in range(num_layers):
                    for h in range(n_kv2):
                        n1_rot = pltpu.roll(new_u32[li, h], shift1, axis=1)
                        tile_u32[slot, g_i, li, h] = jnp.where(
                            m1, n1_rot, tile_u32[slot, g_i, li, h]
                        )

    def _wait_wb_slot(slot: Any) -> None:
        def _wait_one_g(g_i: jax.Array, _: None) -> None:
            v = wb_valid[slot, g_i]

            @pl.when(v != jnp.int32(0))
            def _do_wait() -> None:
                p = wb_phys[slot, g_i]
                off = pl.multiple_of(wb_off[slot, g_i], _LANES)
                for li in range(num_layers):
                    pltpu.make_async_copy(
                        tile_buf.at[slot, g_i, li],
                        kv_out_anys[li].at[p, :, :, :, pl.ds(off, _LANES)],
                        dma_sem.at[slot, g_i, li],
                    ).wait()
                wb_valid[slot, g_i] = jnp.int32(0)

            return None

        lax.fori_loop(0, pipe_g, _wait_one_g, None)

    def _flush_worklist() -> None:
        cnt = wl_cnt[0]

        @pl.when(cnt > jnp.int32(0))
        def _run_flush() -> None:
            for sl in range(2):
                for g_i in range(pipe_g):
                    wb_valid[sl, g_i] = jnp.int32(0)

            n_batches = (cnt + jnp.int32(pipe_g - 1)) // jnp.int32(pipe_g)

            def _one_batch(bi: jax.Array, _: None) -> None:
                slot = bi & jnp.int32(1)
                prev_slot = slot ^ jnp.int32(1)
                base = bi * jnp.int32(pipe_g)

                # Wait any writeback still using `slot` (from bi - 2).
                _wait_wb_slot(slot)

                # SMEM collision check within this G-batch AND against in-flight
                # `prev_slot` (0 collisions in real vLLM; guarantees 0-ULP even on
                # synthetic duplicate-page aliasing tests).
                has_alias = jnp.bool_(False)
                last_idx = cnt - jnp.int32(1)
                for a in range(pipe_g):
                    ia = base + jnp.int32(a)
                    va = ia < cnt
                    ia_safe = jnp.minimum(ia, last_idx)
                    pa = jnp.where(va, wl_phys[ia_safe], jnp.int32(-1))
                    oa = jnp.where(va, wl_off[ia_safe], jnp.int32(-1))
                    for b in range(a + 1, pipe_g):
                        ib = base + jnp.int32(b)
                        vb = ib < cnt
                        ib_safe = jnp.minimum(ib, last_idx)
                        pb = jnp.where(vb, wl_phys[ib_safe], jnp.int32(-2))
                        ob = jnp.where(vb, wl_off[ib_safe], jnp.int32(-2))
                        has_alias = has_alias | (
                            va & vb & (pa == pb) & (oa == ob)
                        )
                    for b in range(pipe_g):
                        vp = wb_valid[prev_slot, b] != jnp.int32(0)
                        has_alias = has_alias | (
                            va
                            & vp
                            & (pa == wb_phys[prev_slot, b])
                            & (oa == wb_off[prev_slot, b])
                        )

                @pl.when(~has_alias)
                def _fast_parallel_batch() -> None:
                    # 1. Start ALL G x L c_old HBM->VMEM DMAs concurrently.
                    def _start_old_loop(g_i: jax.Array, _: None) -> None:
                        idx_g = base + g_i

                        @pl.when(idx_g < cnt)
                        def _start_old_g() -> None:
                            is_full = (wl_lo[idx_g] == jnp.int32(0)) & (
                                wl_hi[idx_g] == jnp.int32(_LANES)
                            )

                            @pl.when(~is_full)
                            def _do_start() -> None:
                                p = wl_phys[idx_g]
                                off = pl.multiple_of(wl_off[idx_g], _LANES)
                                for li in range(num_layers):
                                    pltpu.make_async_copy(
                                        kv_out_anys[li].at[
                                            p, :, :, :, pl.ds(off, _LANES)
                                        ],
                                        tile_buf.at[slot, g_i, li],
                                        dma_sem.at[slot, g_i, li],
                                    ).start()

                        return None

                    lax.fori_loop(0, pipe_g, _start_old_loop, None)

                    # 2. Wait each g_i's L c_old DMAs, blend on VPU, fire L c_wb DMAs.
                    def _compute_wb_loop(g_i: jax.Array, _: None) -> None:
                        idx_g = base + g_i

                        @pl.when(idx_g < cnt)
                        def _compute_and_wb_g() -> None:
                            p = wl_phys[idx_g]
                            off = pl.multiple_of(wl_off[idx_g], _LANES)
                            is_full = (wl_lo[idx_g] == jnp.int32(0)) & (
                                wl_hi[idx_g] == jnp.int32(_LANES)
                            )

                            @pl.when(~is_full)
                            def _wait_old() -> None:
                                for li in range(num_layers):
                                    pltpu.make_async_copy(
                                        kv_out_anys[li].at[
                                            p, :, :, :, pl.ds(off, _LANES)
                                        ],
                                        tile_buf.at[slot, g_i, li],
                                        dma_sem.at[slot, g_i, li],
                                    ).wait()

                            _process_vpu_block(slot, g_i, idx_g)

                            for li in range(num_layers):
                                pltpu.make_async_copy(
                                    tile_buf.at[slot, g_i, li],
                                    kv_out_anys[li].at[
                                        p, :, :, :, pl.ds(off, _LANES)
                                    ],
                                    dma_sem.at[slot, g_i, li],
                                ).start()
                            wb_phys[slot, g_i] = p
                            wb_off[slot, g_i] = off
                            wb_valid[slot, g_i] = jnp.int32(1)

                        return None

                    lax.fori_loop(0, pipe_g, _compute_wb_loop, None)

                @pl.when(has_alias)
                def _safe_serial_batch() -> None:
                    # Flush prev_slot first, then execute each g_i sequentially.
                    _wait_wb_slot(prev_slot)

                    def _serial_loop(g_i: jax.Array, _: None) -> None:
                        idx_g = base + g_i

                        @pl.when(idx_g < cnt)
                        def _serial_g() -> None:
                            p = wl_phys[idx_g]
                            off = pl.multiple_of(wl_off[idx_g], _LANES)
                            is_full = (wl_lo[idx_g] == jnp.int32(0)) & (
                                wl_hi[idx_g] == jnp.int32(_LANES)
                            )

                            @pl.when(~is_full)
                            def _rw_old() -> None:
                                for li in range(num_layers):
                                    pltpu.make_async_copy(
                                        kv_out_anys[li].at[
                                            p, :, :, :, pl.ds(off, _LANES)
                                        ],
                                        tile_buf.at[slot, g_i, li],
                                        dma_sem.at[slot, g_i, li],
                                    ).start()
                                for li in range(num_layers):
                                    pltpu.make_async_copy(
                                        kv_out_anys[li].at[
                                            p, :, :, :, pl.ds(off, _LANES)
                                        ],
                                        tile_buf.at[slot, g_i, li],
                                        dma_sem.at[slot, g_i, li],
                                    ).wait()

                            _process_vpu_block(slot, g_i, idx_g)

                            for li in range(num_layers):
                                pltpu.make_async_copy(
                                    tile_buf.at[slot, g_i, li],
                                    kv_out_anys[li].at[
                                        p, :, :, :, pl.ds(off, _LANES)
                                    ],
                                    dma_sem.at[slot, g_i, li],
                                ).start()
                            for li in range(num_layers):
                                pltpu.make_async_copy(
                                    tile_buf.at[slot, g_i, li],
                                    kv_out_anys[li].at[
                                        p, :, :, :, pl.ds(off, _LANES)
                                    ],
                                    dma_sem.at[slot, g_i, li],
                                ).wait()

                        return None

                    lax.fori_loop(0, pipe_g, _serial_loop, None)

                return None

            lax.fori_loop(0, n_batches, _one_batch, None)
            _wait_wb_slot(jnp.int32(0))
            _wait_wb_slot(jnp.int32(1))
            wl_cnt[0] = jnp.int32(0)

    def _collect_seq(s: jax.Array, _: None) -> None:
        q_start = cu_q_smem[s]
        q_end = cu_q_smem[s + 1]
        q_len = q_end - q_start
        kv_end = kv_lens_smem[s]
        kv_start = kv_end - q_len

        @pl.when((q_len > jnp.int32(0)) & (kv_start >= jnp.int32(0)))
        def _enq_seq() -> None:
            first_blk = lax.shift_right_logical(kv_start, jnp.int32(7))
            last_blk = lax.shift_right_logical(kv_end - jnp.int32(1), jnp.int32(7))
            n_blks = last_blk - first_blk + jnp.int32(1)
            page_base = s * jnp.int32(max_pages_per_seq)

            def _enq_blk(bi: jax.Array, _: None) -> None:
                blk = first_blk + bi
                blk_start = lax.shift_left(blk, jnp.int32(7))
                blk_end = blk_start + jnp.int32(_LANES)
                lo = jnp.maximum(kv_start, blk_start) - blk_start
                hi = jnp.minimum(kv_end, blk_end) - blk_start

                src_tok_lo = q_start + (jnp.maximum(kv_start, blk_start) - kv_start)
                src_blk_off = lax.bitwise_and(src_tok_lo, jnp.int32(-_LANES))
                src_lane_lo = lax.bitwise_and(src_tok_lo, jnp.int32(_LANES - 1))

                logical_p = lax.div(blk_start, ps_i32)
                in_page_off = blk_start - logical_p * ps_i32
                phys_p = page_idx_smem[page_base + logical_p]

                c = wl_cnt[0]
                wl_phys[c] = phys_p
                wl_off[c] = in_page_off
                wl_src_blk[c] = src_blk_off
                wl_lo[c] = lo
                wl_hi[c] = hi
                wl_src_lane[c] = src_lane_lo
                c_next = c + jnp.int32(1)
                wl_cnt[0] = c_next

                if not new_in_vmem:

                    @pl.when(c_next == jnp.int32(worklist_cap))
                    def _flush_full() -> None:
                        _flush_worklist()

                return None

            lax.fori_loop(0, n_blks, _enq_blk, None)

        return None

    lax.fori_loop(0, n_seqs, _collect_seq, None)
    _flush_worklist()


def dspark_direct_kv_write_v2_jax(
    kv_caches: tuple[jax.Array, ...],
    all_k: jax.Array,  # [L, T, nkv, 128] bf16/f32
    all_v: jax.Array,  # [L, T, nkv, 128] bf16/f32
    seq_lens: jax.Array,  # [max_seqs] i32
    block_tables: jax.Array,  # [max_seqs * max_pages_per_seq] i32
    query_start_loc: jax.Array,  # [max_seqs + 1] i32
    request_distribution: jax.Array,  # [3] i32
    *,
    k_scales: tuple[float, ...],
    v_scales: tuple[float, ...],
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Pipelined V2 multi-layer SEQ_ALONG_LANE FP8 KV-cache write (0-ULP drop-in).

    Opt-in via ``TPU_DFLASH_DIRECT_KV_WRITE_V2=1`` (default OFF).
    """
    num_layers = len(kv_caches)
    if num_layers < 1:
        raise ValueError("Expected at least 1 KV cache layer.")
    if len(k_scales) != num_layers or len(v_scales) != num_layers:
        raise ValueError("k_scales/v_scales length must match kv_caches.")

    kc0 = kv_caches[0]
    if kc0.ndim != 5:
        raise ValueError(f"Expected 5D SEQ_ALONG_LANE kv_cache, got {kc0.shape}")
    _, n_kv2, d4, packing, page_size = kc0.shape
    kv_dtype = kc0.dtype
    if (
        packing != _KV_PACKING_FP8
        or d4 * packing != _HEAD_DIM
        or page_size % _LANES != 0
    ):
        raise ValueError(
            f"Unsupported SEQ_ALONG_LANE kv_cache shape {kc0.shape} (dtype={kv_dtype})"
        )
    for li, kc in enumerate(kv_caches):
        if kc.shape != kc0.shape or kc.dtype != kv_dtype:
            raise ValueError(
                f"Layer {li} kv_cache {(kc.shape, kc.dtype)} != layer 0 {(kc0.shape, kv_dtype)}"
            )

    l_in, t_tokens, nkv, hd = all_k.shape
    if (
        l_in != num_layers
        or all_v.shape != all_k.shape
        or nkv * 2 != n_kv2
        or hd != _HEAD_DIM
    ):
        raise ValueError(
            f"all_k/all_v shape {all_k.shape}/{all_v.shape} incompatible with "
            f"L={num_layers}, n_kv2={n_kv2}, hd={_HEAD_DIM}"
        )

    finfo = jnp.finfo(kv_dtype)
    fp8_min = jnp.float32(finfo.min)
    fp8_max = jnp.float32(finfo.max)
    k_s = jnp.asarray(k_scales, dtype=jnp.float32).reshape(num_layers, 1, 1, 1)
    v_s = jnp.asarray(v_scales, dtype=jnp.float32).reshape(num_layers, 1, 1, 1)
    k_fp8 = jnp.clip(all_k.astype(jnp.float32) / k_s, fp8_min, fp8_max).astype(
        kv_dtype
    )
    v_fp8 = jnp.clip(all_v.astype(jnp.float32) / v_s, fp8_min, fp8_max).astype(
        kv_dtype
    )

    t_pad = ((t_tokens + _LANES - 1) // _LANES + 1) * _LANES
    kv_cat = jnp.concatenate([k_fp8, v_fp8], axis=-1).reshape(
        num_layers, t_tokens, n_kv2, _HEAD_DIM
    )
    new_kv_all = (
        jnp.pad(
            kv_cat,
            ((0, 0), (0, t_pad - t_tokens), (0, 0), (0, 0)),
            constant_values=0,
        )
        .reshape(num_layers, t_pad, n_kv2, d4, packing)
        .transpose(0, 2, 3, 4, 1)
    )

    max_seqs = int(seq_lens.shape[0])
    max_pages_per_seq = int(block_tables.shape[0]) // max_seqs
    new_vmem_bytes = num_layers * n_kv2 * d4 * t_pad * 4
    new_in_vmem = (
        t_pad <= _DKV_VMEM_TPAD_CAP and new_vmem_bytes <= _DKV_VMEM_MAX_BYTES
    )
    pipe_g = _DKV_PIPE_G
    if new_in_vmem:
        # Airtight upper bound on total 128-tok blocks across <= max_seqs seqs
        # totaling <= t_tokens <= t_pad: each seq with q_s >= 1 touches at most
        # floor((q_s - 1)/128) + 2 blocks, so sum <= 2 * max_seqs + t_pad // 128.
        wl_cap = max(_DKV_WORKLIST_CAP, 2 * max_seqs + t_pad // _LANES + 2)
        # Pack 4 FP8 bytes along `packing` into uint32 -> 4D (L, n_kv2, d4, t_pad) u32.
        # Last 2 dims are (32, t_pad) -> native (8, 128) sublane/lane tiling, 0 bloat.
        new_kv_u8 = lax.bitcast_convert_type(
            new_kv_all.transpose(0, 1, 2, 4, 3), jnp.uint8
        )
        new_kv_arg = lax.bitcast_convert_type(new_kv_u8, jnp.uint32)
    else:
        wl_cap = _DKV_WORKLIST_CAP
        new_kv_arg = new_kv_all

    in_specs = [pl.BlockSpec(memory_space=pl.ANY) for _ in range(num_layers)] + [
        pl.BlockSpec(memory_space=pltpu.VMEM if new_in_vmem else pl.ANY),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    out_specs = tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in range(num_layers))
    out_shapes = tuple(
        jax.ShapeDtypeStruct(kc.shape, kc.dtype) for kc in kv_caches
    )
    aliases = {li: li for li in range(num_layers)}

    scratch: list[Any] = [
        pltpu.VMEM((2, pipe_g, num_layers, n_kv2, d4, packing, _LANES), kv_dtype),
    ]
    if not new_in_vmem:
        scratch += [
            pltpu.VMEM((num_layers, n_kv2, d4, packing, _LANES), kv_dtype),
            pltpu.SemaphoreType.DMA((num_layers,)),
        ]
    scratch += [
        pltpu.SemaphoreType.DMA((2, pipe_g, num_layers)),
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_phys
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_off
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_src_blk
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_lo
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_hi
        pltpu.SMEM((wl_cap,), jnp.int32),  # wl_src_lane
        pltpu.SMEM((1,), jnp.int32),  # wl_cnt
        pltpu.SMEM((2, pipe_g), jnp.int32),  # wb_phys
        pltpu.SMEM((2, pipe_g), jnp.int32),  # wb_off
        pltpu.SMEM((2, pipe_g), jnp.int32),  # wb_valid
    ]

    return pl.pallas_call(
        functools.partial(
            _direct_kv_write_v2_kernel,
            num_layers=num_layers,
            max_pages_per_seq=max_pages_per_seq,
            page_size=int(page_size),
            new_in_vmem=new_in_vmem,
            pipe_g=pipe_g,
            worklist_cap=wl_cap,
        ),
        grid=(1,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shapes,
        scratch_shapes=scratch,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=16 * 1024 * 1024),
        interpret=interpret,
        name=f"dspark_direct_kv_write_v2_l{num_layers}_{'vmem' if new_in_vmem else 'hbm'}",
    )(
        *kv_caches,
        new_kv_arg,
        seq_lens.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        block_tables.astype(jnp.int32),
        request_distribution.astype(jnp.int32),
    )


def dspark_direct_kv_write_multilayer_jax(
    kv_caches: tuple[jax.Array, ...],
    all_k: jax.Array,  # [L, T, nkv, 128] bf16/f32
    all_v: jax.Array,  # [L, T, nkv, 128] bf16/f32
    seq_lens: jax.Array,  # [max_seqs] i32
    block_tables: jax.Array,  # [max_seqs * max_pages_per_seq] i32
    query_start_loc: jax.Array,  # [max_seqs + 1] i32
    request_distribution: jax.Array,  # [3] i32
    *,
    k_scales: tuple[float, ...],
    v_scales: tuple[float, ...],
    use_v2: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Quantize and scatter-write ``L`` draft layers into SEQ_ALONG_LANE FP8 KV caches.

    Applies per-layer ``(k_scale, v_scale)`` quantization matching
    ``vllm_torchtpu.layers.core.quantization.quantize_kv`` bit-for-bit, packs
    ``[K, V]`` into native ``(L, 2*nkv, d//4, 4, T_pad) f8e4m3fn`` with ``+128``
    guard lanes for safe 128-lane straddle DMAs, and runs ONE fused Pallas
    launch donating all ``L`` KV cache buffers in place.
    """
    if use_v2:
        return dspark_direct_kv_write_v2_jax(
            kv_caches,
            all_k,
            all_v,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            k_scales=k_scales,
            v_scales=v_scales,
            interpret=interpret,
        )
    num_layers = len(kv_caches)
    if num_layers < 1:
        raise ValueError("Expected at least 1 KV cache layer.")
    if len(k_scales) != num_layers or len(v_scales) != num_layers:
        raise ValueError("k_scales/v_scales length must match kv_caches.")

    kc0 = kv_caches[0]
    if kc0.ndim != 5:
        raise ValueError(f"Expected 5D SEQ_ALONG_LANE kv_cache, got {kc0.shape}")
    _, n_kv2, d4, packing, page_size = kc0.shape
    kv_dtype = kc0.dtype
    if packing != _KV_PACKING_FP8 or d4 * packing != _HEAD_DIM or page_size % _LANES != 0:
        raise ValueError(
            f"Unsupported SEQ_ALONG_LANE kv_cache shape {kc0.shape} (dtype={kv_dtype})"
        )
    for li, kc in enumerate(kv_caches):
        if kc.shape != kc0.shape or kc.dtype != kv_dtype:
            raise ValueError(
                f"Layer {li} kv_cache {(kc.shape, kc.dtype)} != layer 0 {(kc0.shape, kv_dtype)}"
            )

    l_in, t_tokens, nkv, hd = all_k.shape
    if l_in != num_layers or all_v.shape != all_k.shape or nkv * 2 != n_kv2 or hd != _HEAD_DIM:
        raise ValueError(
            f"all_k/all_v shape {all_k.shape}/{all_v.shape} incompatible with "
            f"L={num_layers}, n_kv2={n_kv2}, hd={_HEAD_DIM}"
        )

    # Exact per-layer static FP8 quantization matching quantization.py:77-105.
    finfo = jnp.finfo(kv_dtype)
    fp8_min = jnp.float32(finfo.min)
    fp8_max = jnp.float32(finfo.max)
    k_s = jnp.asarray(k_scales, dtype=jnp.float32).reshape(num_layers, 1, 1, 1)
    v_s = jnp.asarray(v_scales, dtype=jnp.float32).reshape(num_layers, 1, 1, 1)
    k_fp8 = jnp.clip(all_k.astype(jnp.float32) / k_s, fp8_min, fp8_max).astype(kv_dtype)
    v_fp8 = jnp.clip(all_v.astype(jnp.float32) / v_s, fp8_min, fp8_max).astype(kv_dtype)

    # Pack [L, T, nkv, 128] K/V -> [L, 2*nkv, 32, 4, T_pad] matching batched_rpa.prepare_inputs.
    # Add +128 trailing guard lanes so src_blk_off + 128 straddle DMAs never read OOB.
    t_pad = ((t_tokens + _LANES - 1) // _LANES + 1) * _LANES
    kv_cat = jnp.concatenate([k_fp8, v_fp8], axis=-1).reshape(
        num_layers, t_tokens, n_kv2, _HEAD_DIM
    )
    new_kv_all = (
        jnp.pad(
            kv_cat,
            ((0, 0), (0, t_pad - t_tokens), (0, 0), (0, 0)),
            constant_values=0,
        )
        .reshape(num_layers, t_pad, n_kv2, d4, packing)
        .transpose(0, 2, 3, 4, 1)
    )

    max_seqs = int(seq_lens.shape[0])
    max_pages_per_seq = int(block_tables.shape[0]) // max_seqs

    in_specs = [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(num_layers)] + [
        pl.BlockSpec(memory_space=pltpu.HBM),  # new_kv_all
        pl.BlockSpec(memory_space=pltpu.SMEM),  # seq_lens
        pl.BlockSpec(memory_space=pltpu.SMEM),  # cu_q
        pl.BlockSpec(memory_space=pltpu.SMEM),  # block_tables
        pl.BlockSpec(memory_space=pltpu.SMEM),  # distribution
    ]
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(num_layers))
    out_shapes = tuple(
        jax.ShapeDtypeStruct(kc.shape, kc.dtype) for kc in kv_caches
    )
    aliases = {li: li for li in range(num_layers)}

    return pl.pallas_call(
        functools.partial(
            _direct_kv_write_multilayer_kernel,
            num_layers=num_layers,
            max_pages_per_seq=max_pages_per_seq,
            page_size=int(page_size),
        ),
        grid=(1,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shapes,
        scratch_shapes=[
            pltpu.VMEM((n_kv2, d4, packing, _LANES), kv_dtype),
            pltpu.VMEM((n_kv2, d4, packing, _LANES), kv_dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=8 * 1024 * 1024),
        interpret=interpret,
        name=f"dspark_direct_kv_write_l{num_layers}",
    )(
        *kv_caches,
        new_kv_all,
        seq_lens.astype(jnp.int32),
        query_start_loc.astype(jnp.int32),
        block_tables.astype(jnp.int32),
        request_distribution.astype(jnp.int32),
    )


_DIRECT_KV_WRITE_OP_REGISTRY: dict[tuple[Any, ...], Any] = {}
_DIRECT_KV_WRITE_OP_COUNTER = 0


def _get_or_build_direct_kv_write_op(
    num_layers: int,
    k_scales: tuple[float, ...],
    v_scales: tuple[float, ...],
    *,
    use_v2: bool = False,
):
    """Build (or reuse) the torch_tpu pallas.jax_op OUTSIDE torch.compile."""
    global _DIRECT_KV_WRITE_OP_COUNTER
    key = (
        int(num_layers),
        tuple(float(s) for s in k_scales),
        tuple(float(s) for s in v_scales),
        bool(use_v2),
    )
    existing = _DIRECT_KV_WRITE_OP_REGISTRY.get(key)
    if existing is not None:
        return existing

    import torch
    from torch_tpu._internal import pallas
    from vllm_torchtpu import envs

    _DIRECT_KV_WRITE_OP_COUNTER += 1
    tag = "v2_" if use_v2 else ""
    op_name = f"pallas::dspark_direct_kv_write_{tag}l{num_layers}_{_DIRECT_KV_WRITE_OP_COUNTER}"

    def _entry(
        kv_caches: list[jax.Array],
        all_k: jax.Array,
        all_v: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> list[jax.Array]:
        return list(
            dspark_direct_kv_write_multilayer_jax(
                tuple(kv_caches),
                all_k,
                all_v,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                k_scales=key[1],
                v_scales=key[2],
                use_v2=key[3],
            )
        )

    # pallas.jax_op expands donate_argnums=(0,) across all num_layers elements
    # of kv_caches: list[jax.Array] into tensor_donate_argnums=[0..num_layers-1].
    donate_argnums = None if envs.TPU_KERNEL_ITER_MODE else (0,)
    op = pallas.jax_op(op_name, _entry, donate_argnums=donate_argnums)

    def _fake(
        kv_caches: list[torch.Tensor],
        all_k: torch.Tensor,
        all_v: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> list[torch.Tensor]:
        return [torch.empty_like(kc) for kc in kv_caches]

    op.register_fake(_fake)
    _DIRECT_KV_WRITE_OP_REGISTRY[key] = op
    return op


@dataclass(frozen=True)
class DirectKVWriteHandle:
    """Pre-registered handle built OUTSIDE ``torch.compile``."""

    op: Any
    num_layers: int
    k_scales: tuple[float, ...]
    v_scales: tuple[float, ...]
    torch_mod: Any
    get_vllm_model_wrapper_context: Callable[[], Any]
    is_pcp_streaming_attention_metadata: Callable[[Any], bool]
    synchronize_tensors: Callable[..., Any]
    is_forward_context_available: Callable[[], bool] | None = None
    get_forward_context: Callable[[], Any] | None = None

    def run(
        self,
        draft_layers: list[Any] | tuple[Any, ...],
        roped_k_all: Any,
        all_v: Any,
        draft_md_tuple: tuple[Any, ...],
    ) -> bool:
        return run_dspark_direct_kv_write(
            self, draft_layers, roped_k_all, all_v, draft_md_tuple
        )


def register_dspark_direct_kv_write_op(
    draft_layers: list[Any] | tuple[Any, ...],
) -> DirectKVWriteHandle | None:
    """Pre-register fused multi-layer direct KV-write op OUTSIDE ``torch.compile``.

    Enforces safety guardrails (per-layer ``k_scale``/``v_scale``,
    ``SEQ_ALONG_LANE`` FP8 layout, ``dcp==1``, ``pcp==1``, ``not _bm_kernel``,
    ``nkv==1``, ``hd==128``). Returns ``None`` when disabled or ineligible.
    """
    if not dflash_direct_kv_write_enabled() or not draft_layers:
        return None

    import torch
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
    from vllm_torchtpu.layers.adapter.attention import (
        PallasBatchedRPAAttentionBackendImpl,
        get_vllm_model_wrapper_context,
        is_pcp_streaming_attention_metadata,
        synchronize_tensors,
    )

    k_scales: list[float] = []
    v_scales: list[float] = []
    for layer in draft_layers:
        sub_attn = getattr(layer, "self_attn", None)
        attn_obj = getattr(sub_attn, "attn", None) if sub_attn is not None else None
        impl = getattr(attn_obj, "impl", None) if attn_obj is not None else None
        if not isinstance(impl, PallasBatchedRPAAttentionBackendImpl):
            return None
        if (
            impl.kv_layout is not batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
            or impl.kv_cache_quantized_dtype != torch.float8_e4m3fn
            or impl.dcp_world_size != 1
            or impl._bm_kernel
            or impl.kv_sharing_target_layer_name is not None
            or int(getattr(sub_attn, "num_kv_heads", 0)) != 1
            or int(getattr(sub_attn, "head_dim", 0)) != _HEAD_DIM
        ):
            return None
        ks = float(getattr(attn_obj, "_k_scale_float", 1.0))
        vs = float(getattr(attn_obj, "_v_scale_float", 1.0))
        if ks == 0.0 or vs == 0.0:
            return None
        k_scales.append(ks)
        v_scales.append(vs)

    use_v2 = dflash_direct_kv_write_v2_enabled()
    op = _get_or_build_direct_kv_write_op(
        num_layers=len(draft_layers),
        k_scales=tuple(k_scales),
        v_scales=tuple(v_scales),
        use_v2=use_v2,
    )
    return DirectKVWriteHandle(
        op=op,
        num_layers=len(draft_layers),
        k_scales=tuple(k_scales),
        v_scales=tuple(v_scales),
        torch_mod=torch,
        get_vllm_model_wrapper_context=get_vllm_model_wrapper_context,
        is_pcp_streaming_attention_metadata=is_pcp_streaming_attention_metadata,
        synchronize_tensors=synchronize_tensors,
        is_forward_context_available=is_forward_context_available,
        get_forward_context=get_forward_context,
    )


def run_dspark_direct_kv_write(
    handle: DirectKVWriteHandle | None,
    draft_layers: list[Any] | tuple[Any, ...],
    roped_k_all: Any,  # [L, T, 1, 128]
    all_v: Any,  # [L, T, 1, 128]
    draft_md_tuple: tuple[Any, ...],
) -> bool:
    """Traced inside ``@torch.compile`` ctx-KV update.

    Reads no environment variables, imports nothing, and constructs no custom
    ops. Returns ``True`` if all draft KV caches were updated via the direct
    Pallas op, or ``False`` to fall back cleanly to the stock ``attn_impl.forward``
    loop.
    """
    if handle is None or len(draft_layers) != handle.num_layers:
        return False
    if len(draft_md_tuple) != handle.num_layers:
        return False

    ctx = handle.get_vllm_model_wrapper_context()
    if ctx.kv_cache_bundle is not None:
        return False
    vllm_config = ctx.vllm_config
    if (
        vllm_config is not None
        and vllm_config.parallel_config.prefill_context_parallel_size > 1
    ):
        return False
    mesh = ctx.mesh
    if mesh is not None and mesh.size != 1:
        return False

    md0 = draft_md_tuple[0]
    if md0 is None or handle.is_pcp_streaming_attention_metadata(md0):
        return False
    # Guard pltpu.SMEM footprint of flattened block_tables (e.g. max-model-len=1M
    # at high max_seqs can exceed TPU SMEM; fall back cleanly to RPA).
    bt_numel = md0.block_tables.numel()
    if isinstance(bt_numel, int) and bt_numel * 4 > 512 * 1024:
        return False
    # All draft layers must share the same KV-group metadata tensors.
    for md in draft_md_tuple[1:]:
        if (
            md is None
            or handle.is_pcp_streaming_attention_metadata(md)
            or md.seq_lens is not md0.seq_lens
            or md.block_tables is not md0.block_tables
            or md.query_start_loc is not md0.query_start_loc
            or md.request_distribution is not md0.request_distribution
        ):
            return False

    torch_mod = handle.torch_mod
    virtual_engine = (
        handle.get_forward_context().virtual_engine
        if (
            handle.get_forward_context is not None
            and handle.is_forward_context_available is not None
            and handle.is_forward_context_available()
        )
        else 0
    )
    kv_caches = []
    for li, layer in enumerate(draft_layers):
        attn_obj = layer.self_attn.attn
        impl = attn_obj.impl
        if (
            impl._bm_kernel
            or float(attn_obj._k_scale_float) != handle.k_scales[li]
            or float(attn_obj._v_scale_float) != handle.v_scales[li]
        ):
            return False
        raw_kv = attn_obj.kv_cache
        kc = raw_kv[virtual_engine] if isinstance(raw_kv, list) else raw_kv
        if (
            kc is None
            or kc.numel() == 0
            or kc.ndim != 5
            or kc.dtype != torch_mod.float8_e4m3fn
            or kc.shape[1] != 2
            or kc.shape[2] != _HEAD_DIM // _KV_PACKING_FP8
            or kc.shape[3] != _KV_PACKING_FP8
            or kc.shape[4] % _LANES != 0
        ):
            return False
        kv_caches.append(kc)

    updated_caches = handle.op(
        kv_caches,
        roped_k_all.contiguous(),
        all_v.contiguous(),
        md0.seq_lens,
        md0.block_tables,
        md0.query_start_loc,
        md0.request_distribution,
    )
    is_compiling = torch_mod.compiler.is_compiling()
    for kc, new_kc in zip(kv_caches, updated_caches):
        if new_kc.shape != kc.shape:
            raise RuntimeError(
                "DSpark direct KV-write kernel returned incompatible KV cache shape: "
                f"expected {tuple(kc.shape)}, got {tuple(new_kc.shape)}."
            )
        if is_compiling:
            kc.copy_(new_kc)
        else:
            kc.set_(new_kc)
    if not is_compiling:
        handle.synchronize_tensors(*kv_caches, wait=False)
    return True

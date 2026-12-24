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
"""Fused Cycle-1 Dual-Bank SWA-128 + Online LSE Merge kernel for GLM-5.4 MLA.

In GLM-5.4's loop region, Cycle 1 runs Dual-Bank Attention:
- Bank A: Top-2048 Sparse MLA over Cycle 0's KV cache -> ``(prefix_out, prefix_lse)``.
- Bank B: Causal SWA-W (W=128) local attention over Cycle 1's own KV cache.

Instead of materializing ``[T, H, 640]`` concatenated queries, running 64+
per-token SparseCore gather + MLA calls over ``T * 128`` redundant KV entries,
and executing a separate HBM-bound ``merge_attn_lse_pair`` XLA fusion, this
module:

1. Gathers ONLY the ``<= W - 1`` cached prefix tokens per active sequence
   (``num_active_seqs * P`` rows, 100x-500x smaller than ``T * W``).
2. Runs a dedicated double-buffered TensorCore Pallas kernel over ragged
   per-sequence query tiles (sharing one contiguous ``2 * P``-token KV window
   of prefix + current-chunk tokens per tile), accepting split ``(ql_nope, q_pe)``
   directly without concatenating ``[T, H, 640]``.
3. Fuses the exact float32 online LSE merge directly with ``(prefix_out,
   prefix_lse)`` in VMEM, aliasing ``prefix_out`` in-place and skipping both
   prefix gather and Bank B compute on non-merging DCP ranks (while keeping the
   compiled graph identical across DCP peers for precompile peer replay).
"""

from __future__ import annotations

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import (
    dsa_gather,
    native_sc_gather,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
_NOPE_DIM = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES  # 512
_ROPE_DIM = kv_cache_utils.TILE_LANE_BYTES // 2  # 64
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def cdiv(a: int, b: int) -> int:
    assert b != 0
    return (a + b - 1) // b


def align_to(x: int, a: int) -> int:
    return cdiv(x, a) * a


def select_swa_bq(num_tokens: int, prefix_pad: int) -> int:
    """Choose a query tile size ``bq`` dividing ``prefix_pad`` (multiple of 128).

    - Prefill (``T >= 128``): ``bq = 64`` (sub-chunked at ``q_chunk = 16`` inside
      the kernel so KV unpack is amortized across 64 queries with minimal VMEM
      register pressure).
    - Decode / MTP (``T < 128``): ``bq = 8`` (covers q_len=6 MTP5 in one tile
      per sequence and keeps 8-sublane LSE alignment).
    """
    target = 64 if num_tokens >= 128 else 8
    bq = min(target, prefix_pad)
    while bq > 1 and prefix_pad % bq != 0:
        bq //= 2
    return bq


def build_swa_prefix_indices(
    seq_lens: jax.Array,  # i32[S]
    cu_q_lens: jax.Array,  # i32[S + 1]
    block_tables: jax.Array,  # i32[S * pages_per_seq]
    num_seqs: jax.Array,  # i32[]
    *,
    window_size: int,
    prefix_pad: int,
    padded_num_seqs: int,
    page_size: int,
    total_num_pages: int,
) -> jax.Array:
    """Build physical cache row indices ``i32[padded_num_seqs, prefix_pad]`` for
    ONLY the ``<= window_size - 1`` cached prefix tokens per sequence.

    Slot ``j`` in ``[0, prefix_pad)`` holds global position
    ``prefix_len - prefix_pad + j`` (ascending order, ending at ``prefix_len - 1``
    immediately before the current chunk's first token at ``prefix_len``).
    Slots outside ``[0, prefix_len)``, outside the causal ``window_size`` reach
    of ``prefix_len``, or belonging to inactive/padded sequences are prime-scattered
    across ``total_num_pages`` to avoid SparseCore HBM bank hotspots.
    """
    num_seq_slots = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // num_seq_slots
    page_table = block_tables.reshape(num_seq_slots, pages_per_seq)

    seq_ids = jnp.arange(num_seq_slots, dtype=jnp.int32)
    active = seq_ids < num_seqs
    q_lens = jnp.maximum(cu_q_lens[1:] - cu_q_lens[:-1], 0)
    prefix_lens = seq_lens - q_lens

    j_idx = jnp.arange(prefix_pad, dtype=jnp.int32)
    pos = prefix_lens[:, None] - prefix_pad + j_idx[None, :]  # [S, P]
    in_window = (prefix_pad - j_idx[None, :]) < window_size
    valid = active[:, None] & (q_lens[:, None] > 0) & in_window & (pos >= 0)
    logical_idx = jnp.where(valid, pos, jnp.int32(-1))

    is_pad = logical_idx < 0
    safe_pos = jnp.maximum(logical_idx, 0)
    seq_page = jnp.clip(safe_pos // page_size, 0, pages_per_seq - 1)
    tok_off = safe_pos % page_size
    page_ids = jnp.take_along_axis(page_table, seq_page, axis=1)

    if padded_num_seqs > num_seq_slots:
        pad_rows = padded_num_seqs - num_seq_slots
        page_ids = jnp.pad(page_ids, ((0, pad_rows), (0, 0)))
        tok_off = jnp.pad(tok_off, ((0, pad_rows), (0, 0)))
        is_pad = jnp.pad(is_pad, ((0, pad_rows), (0, 0)), constant_values=True)

    flat_idx = jnp.arange(padded_num_seqs * prefix_pad, dtype=jnp.int32).reshape(
        padded_num_seqs, prefix_pad
    )
    scattered_page = (flat_idx * 104729) % total_num_pages
    scattered_off = (flat_idx * 15485863) % page_size
    phys_page = jnp.where(is_pad, scattered_page, page_ids)
    phys_off = jnp.where(is_pad, scattered_off, tok_off)
    return (phys_page * page_size + phys_off).astype(jnp.int32)


def build_swa_tile_schedule(
    cu_q_lens: jax.Array,  # i32[S + 1]
    num_seqs: jax.Array,  # i32[]
    *,
    num_tokens: int,
    bq: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Flatten ragged per-sequence query tiles into a 1D schedule.

    Each tile belongs to exactly one sequence and covers ``1..bq`` contiguous
    tokens so all queries in the tile share one contiguous KV window and the
    Pallas kernel double-buffers cleanly across both intra-sequence tiles and
    inter-sequence boundaries (including decode ``q_len=1``).

    Returns:
      ``(tile_seq, tile_q_start, tile_q_len, num_live_tiles)`` where the first
      three are ``i32[max_tiles]`` and ``num_live_tiles`` is scalar ``i32``.
    """
    num_seq_slots = cu_q_lens.shape[0] - 1
    max_tiles = cdiv(num_tokens, bq) + num_seq_slots

    q_starts = cu_q_lens[:-1]
    q_ends = cu_q_lens[1:]
    active = jnp.arange(num_seq_slots, dtype=jnp.int32) < num_seqs
    q_lens = jnp.where(active, jnp.maximum(q_ends - q_starts, 0), 0)
    tiles_per_seq = (q_lens + bq - 1) // bq
    cu_tiles = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(tiles_per_seq)])
    num_live_tiles = cu_tiles[-1]

    tile_ids = jnp.arange(max_tiles, dtype=jnp.int32)
    tile_seq = jnp.minimum(
        jnp.searchsorted(cu_tiles[1:], tile_ids, side="right").astype(jnp.int32),
        num_seq_slots - 1,
    )
    local_tile_idx = tile_ids - cu_tiles[tile_seq]
    tile_q_start = q_starts[tile_seq] + local_tile_idx * bq
    tile_q_end = jnp.minimum(tile_q_start + bq, q_ends[tile_seq])
    tile_q_len = jnp.where(
        tile_ids < num_live_tiles,
        jnp.maximum(tile_q_end - tile_q_start, 0),
        0,
    )
    return tile_seq, tile_q_start, tile_q_len, num_live_tiles


def _swa_window_lse_merge_kernel(
    # Scalar prefetches (SMEM)
    tile_seq_ref,  # i32[max_tiles]
    tile_q_start_ref,  # i32[max_tiles]
    tile_q_len_ref,  # i32[max_tiles]
    seq_lens_ref,  # i32[max_num_seqs]
    cu_q_lens_ref,  # i32[max_num_seqs + 1]
    sem_ids_ref,  # i32[2] (bi_sem_idx, bo_sem_idx)
    bo_meta_ref,  # i32[4] (q_start_0, q_start_1, t_len_0, t_len_1)
    # HBM inputs
    q_nope_hbm_ref,  # q_dtype[T, H, 512]
    q_pe_hbm_ref,  # q_dtype[T, H, 64]
    curr_nope_hbm_ref,  # u32[T, 128] (0% HBM/VMEM padding; exact SC word format)
    curr_rope_hbm_ref,  # f32[T, 128] (0% HBM/VMEM padding; 64 rope + 64 zeros)
    prefix_nope_hbm_ref,  # u32[S_pad, P, 128] (same word format as curr_nope!)
    prefix_rope_hbm_ref,  # SC: u32[S_pad, P//4, 128] | TC: u8[S_pad, P, 128]
    prefix_out_hbm_ref,  # q_dtype[T, H, 512] (aliased with o_hbm_ref)
    prefix_lse_hbm_ref,  # f32[T, num_l_heads] (aliased with lse_out if return_lse)
    # HBM outputs + VMEM scratch refs
    *rest_refs,
    sm_scale: float,
    k_scale: float,
    window_size: int,
    prefix_pad: int,
    bq: int,
    sparsecore_layout: bool,
    return_lse: bool,
):
    if return_lse:
        (
            o_hbm_ref,
            lse_out_hbm_ref,
            bq_nope_x2_ref,
            bq_pe_x2_ref,
            bpref_out_x2_ref,
            bpref_lse_x2_ref,
            bo_x2_ref,
            blse_out_x2_ref,
            bkv_nope_x2_ref,
            bcurr_rope_x2_ref,
            bpref_rope_x2_ref,
            lse_a_1d_ref,
            lse_out_1d_ref,
            sems,
        ) = rest_refs
    else:
        (
            o_hbm_ref,
            bq_nope_x2_ref,
            bq_pe_x2_ref,
            bpref_out_x2_ref,
            bpref_lse_x2_ref,
            bo_x2_ref,
            bkv_nope_x2_ref,
            bcurr_rope_x2_ref,
            bpref_rope_x2_ref,
            lse_a_1d_ref,
            sems,
        ) = rest_refs
        lse_out_hbm_ref = None
        blse_out_x2_ref = None
        lse_out_1d_ref = None

    _, num_q_heads, nope_dim = q_nope_hbm_ref.shape
    q_dtype = q_nope_hbm_ref.dtype
    bkv = 2 * prefix_pad
    pid = pl.program_id(0)
    num_live_tiles = pl.num_programs(0)

    def _async_copy(src, dst, sem, wait: bool):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _tile_params(tile_idx):
        seq_idx = tile_seq_ref[tile_idx]
        q_start = tile_q_start_ref[tile_idx]
        t_len = tile_q_len_ref[tile_idx]
        seq_q_start = cu_q_lens_ref[seq_idx]
        seq_q_len = cu_q_lens_ref[seq_idx + 1] - seq_q_start
        prefix_len = seq_lens_ref[seq_idx] - seq_q_len
        local_q_off = q_start - seq_q_start
        use_prefix = local_q_off < prefix_pad
        needs_prefix_dma = jnp.logical_and(use_prefix, prefix_len > 0)
        curr_start = jnp.where(
            use_prefix,
            seq_q_start,
            seq_q_start + local_q_off - prefix_pad,
        )
        curr_len = jnp.where(
            use_prefix,
            local_q_off + t_len,
            prefix_pad + t_len,
        )
        curr_vmem_off = jnp.where(use_prefix, prefix_pad, 0)
        return (
            seq_idx,
            q_start,
            t_len,
            prefix_len,
            local_q_off,
            use_prefix,
            needs_prefix_dma,
            curr_start,
            curr_len,
            curr_vmem_off,
        )

    def _fetch_tile(tile_idx, slot, *, wait: bool):
        (
            seq_idx,
            q_start,
            t_len,
            _prefix_len,
            _local_q_off,
            _use_prefix,
            needs_prefix_dma,
            curr_start,
            curr_len,
            curr_vmem_off,
        ) = _tile_params(tile_idx)

        if not wait:
            _async_copy(
                q_nope_hbm_ref.at[pl.ds(q_start, t_len)],
                bq_nope_x2_ref.at[slot, pl.ds(0, t_len)],
                sems.at[0, slot],
                False,
            )
            _async_copy(
                q_pe_hbm_ref.at[pl.ds(q_start, t_len)],
                bq_pe_x2_ref.at[slot, pl.ds(0, t_len)],
                sems.at[1, slot],
                False,
            )
            # Disjoint [q_start, q_start+t_len) per tile makes in-place aliasing safe.
            _async_copy(
                prefix_out_hbm_ref.at[pl.ds(q_start, t_len)],
                bpref_out_x2_ref.at[slot, pl.ds(0, t_len)],
                sems.at[2, slot],
                False,
            )
            _async_copy(
                prefix_lse_hbm_ref.at[pl.ds(q_start, t_len)],
                bpref_lse_x2_ref.at[slot, pl.ds(0, t_len)],
                sems.at[3, slot],
                False,
            )
            # Current-chunk NOPE lands at [curr_vmem_off : curr_vmem_off+curr_len]
            # inside the unified bkv_nope_x2 buffer (no VMEM concat or lax.cond!).
            _async_copy(
                curr_nope_hbm_ref.at[pl.ds(curr_start, curr_len)],
                bkv_nope_x2_ref.at[slot, pl.ds(curr_vmem_off, curr_len)],
                sems.at[4, slot],
                False,
            )
            _async_copy(
                curr_rope_hbm_ref.at[pl.ds(curr_start, curr_len)],
                bcurr_rope_x2_ref.at[slot, pl.ds(0, curr_len)],
                sems.at[5, slot],
                False,
            )

            @pl.when(needs_prefix_dma)
            def _start_prefix():
                _async_copy(
                    prefix_nope_hbm_ref.at[seq_idx],
                    bkv_nope_x2_ref.at[slot, pl.ds(0, prefix_pad)],
                    sems.at[6, slot],
                    False,
                )
                _async_copy(
                    prefix_rope_hbm_ref.at[seq_idx],
                    bpref_rope_x2_ref.at[slot],
                    sems.at[7, slot],
                    False,
                )
        else:
            for vref, s_id in (
                (bq_nope_x2_ref.at[slot, pl.ds(0, t_len)], 0),
                (bq_pe_x2_ref.at[slot, pl.ds(0, t_len)], 1),
                (bpref_out_x2_ref.at[slot, pl.ds(0, t_len)], 2),
                (bpref_lse_x2_ref.at[slot, pl.ds(0, t_len)], 3),
                (bkv_nope_x2_ref.at[slot, pl.ds(curr_vmem_off, curr_len)], 4),
                (bcurr_rope_x2_ref.at[slot, pl.ds(0, curr_len)], 5),
            ):
                _async_copy(vref, vref, sems.at[s_id, slot], True)

            @pl.when(needs_prefix_dma)
            def _wait_prefix():
                pn = bkv_nope_x2_ref.at[slot, pl.ds(0, prefix_pad)]
                pr = bpref_rope_x2_ref.at[slot]
                _async_copy(pn, pn, sems.at[6, slot], True)
                _async_copy(pr, pr, sems.at[7, slot], True)

    def _send_out(q_start, t_len, slot, *, wait: bool):
        if not wait:
            bo_meta_ref[slot] = q_start
            bo_meta_ref[slot + 2] = t_len
            _async_copy(
                bo_x2_ref.at[slot, pl.ds(0, t_len)],
                o_hbm_ref.at[pl.ds(q_start, t_len)],
                sems.at[8, slot],
                False,
            )
            if return_lse:
                assert blse_out_x2_ref is not None and lse_out_hbm_ref is not None
                _async_copy(
                    blse_out_x2_ref.at[slot, pl.ds(0, t_len)],
                    lse_out_hbm_ref.at[pl.ds(q_start, t_len)],
                    sems.at[9, slot],
                    False,
                )
        else:
            old_t_len = bo_meta_ref[slot + 2]
            bo_vref = bo_x2_ref.at[slot, pl.ds(0, old_t_len)]
            _async_copy(bo_vref, bo_vref, sems.at[8, slot], True)
            if return_lse:
                assert blse_out_x2_ref is not None
                lse_vref = blse_out_x2_ref.at[slot, pl.ds(0, old_t_len)]
                _async_copy(lse_vref, lse_vref, sems.at[9, slot], True)

    def _load_kv(slot, use_prefix, prefix_len, local_q_off, curr_len):
        # NOPE is already assembled directly in bkv_nope_x2_ref[slot] as u32[bkv, 128].
        k_nope_u8 = pltpu.bitcast(bkv_nope_x2_ref.at[slot][...], jnp.uint8)
        k_nope_fp8 = pltpu.bitcast(k_nope_u8.reshape(bkv, nope_dim), jnp.float8_e4m3fn)

        def _rope_with_prefix():
            pr = bpref_rope_x2_ref.at[slot][...]
            if sparsecore_layout:
                pr = pltpu.bitcast(pr, jnp.uint8).reshape(prefix_pad, 128)
            pr_q = pltpu.bitcast(pr, jnp.float8_e4m3fn).astype(q_dtype)
            cr_q = bcurr_rope_x2_ref.at[slot, pl.ds(0, prefix_pad)][...].astype(q_dtype)
            return (
                jnp.concatenate([pr_q, cr_q], axis=0),
                prefix_len - prefix_pad,
                prefix_pad + curr_len,
            )

        def _rope_curr_only():
            return (
                bcurr_rope_x2_ref.at[slot][...].astype(q_dtype),
                prefix_len + local_q_off - prefix_pad,
                curr_len,
            )

        k_rope, k_base, k_valid_end = lax.cond(
            use_prefix, _rope_with_prefix, _rope_curr_only
        )
        # Zero invalid KV rows before casting/dot so FP8 NaNs in scattered "-1"
        # prefix slots or unused tail rows can never produce 0 * NaN = NaN.
        row_n = lax.broadcasted_iota(jnp.int32, k_nope_fp8.shape, 0)
        valid_n = ((k_base + row_n) >= 0) & (row_n < k_valid_end)
        k_nope = jnp.where(valid_n, k_nope_fp8, 0).astype(q_dtype)

        row_r = lax.broadcasted_iota(jnp.int32, k_rope.shape, 0)
        valid_r = ((k_base + row_r) >= 0) & (row_r < k_valid_end)
        k_rope = jnp.where(valid_r, k_rope, 0)
        return k_nope, k_rope, k_base, k_valid_end

    def _load_prefix_lse_chunk(slot, c_start: int, chunk_q: int):
        if num_q_heads % 128 == 0 and chunk_q >= 8:
            return bpref_lse_x2_ref.at[slot, pl.ds(c_start, chunk_q)][...].reshape(
                chunk_q * num_q_heads
            )
        for i in range(chunk_q):
            start = i * num_q_heads
            lse_a_1d_ref[pl.ds(start, num_q_heads)] = bpref_lse_x2_ref.at[
                slot, c_start + i
            ][:num_q_heads]
        return lse_a_1d_ref[...]

    def _store_merged_lse_chunk(slot, c_start: int, chunk_q: int, merged_lse):
        assert blse_out_x2_ref is not None and lse_out_1d_ref is not None
        if num_q_heads % 128 == 0 and chunk_q >= 8:
            blse_out_x2_ref.at[slot, pl.ds(c_start, chunk_q)][...] = merged_lse.reshape(
                chunk_q, num_q_heads
            )
            return
        lse_out_1d_ref[...] = merged_lse
        for i in range(chunk_q):
            start = i * num_q_heads
            blse_out_x2_ref.at[slot, c_start + i][:num_q_heads] = lse_out_1d_ref[
                pl.ds(start, num_q_heads)
            ]

    @pl.when(pid == 0)
    def prologue():
        _fetch_tile(0, 0, wait=False)

    # Double-buffered main step.
    bi_slot = sem_ids_ref[0]
    next_pid = pid + 1
    next_bi_slot = lax.select(bi_slot == 0, 1, 0)

    @pl.when(next_pid < num_live_tiles)
    def prefetch_next():
        sem_ids_ref[0] = next_bi_slot
        _fetch_tile(next_pid, next_bi_slot, wait=False)

    bo_slot = sem_ids_ref[1]
    sem_ids_ref[1] = lax.select(bo_slot == 0, 1, 0)

    _fetch_tile(pid, bi_slot, wait=True)

    @pl.when(pid >= 2)
    def wait_prev_send():
        _send_out(0, 0, bo_slot, wait=True)

    (
        _seq_idx,
        q_start,
        t_len,
        prefix_len,
        local_q_off,
        use_prefix,
        _needs_prefix_dma,
        _curr_start,
        curr_len,
        _curr_vmem_off,
    ) = _tile_params(pid)

    k_nope, k_rope, k_base, k_valid_end = _load_kv(
        bi_slot, use_prefix, prefix_len, local_q_off, curr_len
    )

    q_chunk = 16 if bq >= 16 and bq % 16 == 0 else bq
    num_q_chunks = bq // q_chunk
    k_col = lax.broadcasted_iota(jnp.int32, (1, bkv), 1)
    k_pos = k_base + k_col
    k_valid_2d = (k_pos >= 0) & (k_col < k_valid_end)
    score_scale_log2 = sm_scale * k_scale * _LOG2E
    q_iota_base = (
        lax.broadcasted_iota(jnp.int32, (q_chunk * num_q_heads, 1), 0) // num_q_heads
    )

    # Sub-chunk queries into q_chunk=16 blocks so live VMEM stays compact (~6 MB)
    # and LLO can interleave MXU (QK^T / PV) with VPU (exp2 softmax / LSE merge).
    for c_idx in range(num_q_chunks):
        c_start = c_idx * q_chunk
        q_nope_2d = bq_nope_x2_ref.at[bi_slot, pl.ds(c_start, q_chunk)][...].reshape(
            q_chunk * num_q_heads, nope_dim
        )
        q_pe_64 = bq_pe_x2_ref.at[bi_slot, pl.ds(c_start, q_chunk)][...].reshape(
            q_chunk * num_q_heads, _ROPE_DIM
        )
        q_pe_128 = jnp.pad(q_pe_64, ((0, 0), (0, 128 - _ROPE_DIM)))

        # Split-Q attention scores in log2 frame (no [T, H, 640] concat!).
        s_log2 = (
            jnp.einsum(
                "nd,md->nm", q_nope_2d, k_nope, preferred_element_type=jnp.float32
            )
            + jnp.einsum(
                "nd,md->nm", q_pe_128, k_rope, preferred_element_type=jnp.float32
            )
        ) * score_scale_log2

        # Causal + sliding-window mask: 0 <= q_pos - k_pos < window_size.
        q_pos = prefix_len + local_q_off + c_start + q_iota_base
        keep = k_valid_2d & (
            (q_pos - k_pos).astype(jnp.uint32) < jnp.uint32(window_size)
        )
        s_log2 = jnp.where(keep, s_log2, jnp.finfo(jnp.float32).min)

        # Single-cycle hardware exp2 softmax + 1-pass bf16 PV (512-wide only).
        m_b_log2 = jnp.max(s_log2, axis=1)  # [q_chunk * H] f32
        p = jnp.exp2(s_log2 - m_b_log2[:, None])
        l_b = jnp.sum(p, axis=1)  # [q_chunk * H] f32
        pv_b = jnp.einsum(
            "nm,md->nd", p.astype(q_dtype), k_nope, preferred_element_type=jnp.float32
        )
        m_b = m_b_log2 * _LN2
        lse_b = m_b + jnp.log(l_b)  # [q_chunk * H] f32

        # Exact float32 online LSE merge with Bank A using 1 scalar reciprocal per
        # (token, head) and folding k_scale into wb.
        lse_a = _load_prefix_lse_chunk(bi_slot, c_start, q_chunk)
        finite_a = (lse_a > -jnp.inf) & (lse_a < jnp.inf)
        safe_la = jnp.where(finite_a, lse_a, -jnp.inf)
        m_ab = jnp.maximum(safe_la, lse_b)
        alpha_a = jnp.where(finite_a, jnp.exp(safe_la - m_ab), 0.0)
        alpha_b = jnp.exp(m_b - m_ab)
        denom = alpha_a + alpha_b * l_b
        inv_denom = lax.div(jnp.ones_like(denom), denom)
        wa = alpha_a * inv_denom
        wb = alpha_b * inv_denom * k_scale

        out_a = (
            bpref_out_x2_ref.at[bi_slot, pl.ds(c_start, q_chunk)][...]
            .reshape(q_chunk * num_q_heads, nope_dim)
            .astype(jnp.float32)
        )
        merged = wa[:, None] * out_a + wb[:, None] * pv_b
        bo_x2_ref.at[bo_slot, pl.ds(c_start, q_chunk)][...] = merged.astype(
            q_dtype
        ).reshape(q_chunk, num_q_heads, nope_dim)
        if return_lse:
            _store_merged_lse_chunk(bo_slot, c_start, q_chunk, m_ab + jnp.log(denom))

    _send_out(q_start, t_len, bo_slot, wait=False)

    @pl.when(pid == num_live_tiles - 1)
    def epilogue():
        _send_out(0, 0, 0, wait=True)

        @pl.when(num_live_tiles >= 2)
        def _wait_slot_1():
            _send_out(0, 0, 1, wait=True)


def _unpack_prefix_cache_cpu(
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    prefix_physical_idx: jax.Array,  # i32[S, P]
    cache_layout: str,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX CPU-runnable prefix gather & unpack for reference testing."""
    num_seqs, prefix_pad = prefix_physical_idx.shape
    flat_idx = prefix_physical_idx.reshape(-1)

    if cache_layout == sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT:
        rows = cache_kv_nope.reshape(-1, native_sc_gather.UNIFIED_TOKEN_WORDS)[flat_idx]
        nope_words = rows[:, :128]  # u32[N, 128]
        rope_words = rows[:, 128:]  # u32[N, 16]
    elif cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT:
        assert cache_kv_rope is not None
        nope_words = cache_kv_nope.reshape(-1, 128)[flat_idx]
        total_tokens = cache_kv_nope.size // 128
        rw = cache_kv_rope.size // total_tokens
        rope_words = cache_kv_rope.reshape(-1, rw)[flat_idx][:, :16]
    else:
        assert cache_kv_rope is not None
        nope_u8 = cache_kv_nope.reshape(-1, 4, 128)[flat_idx].reshape(
            num_seqs, prefix_pad, _NOPE_DIM
        )
        rope_u8 = cache_kv_rope.reshape(-1, 128)[flat_idx].reshape(
            num_seqs, prefix_pad, 128
        )[:, :, :_ROPE_DIM]
        return (
            lax.bitcast_convert_type(nope_u8, jnp.float8_e4m3fn),
            lax.bitcast_convert_type(rope_u8, jnp.float8_e4m3fn),
        )

    def _unpack_words(words: jax.Array, width: int) -> jax.Array:
        b0 = (words & jnp.uint32(0xFF)).astype(jnp.uint8)
        b1 = ((words >> 8) & jnp.uint32(0xFF)).astype(jnp.uint8)
        b2 = ((words >> 16) & jnp.uint32(0xFF)).astype(jnp.uint8)
        b3 = ((words >> 24) & jnp.uint32(0xFF)).astype(jnp.uint8)
        u8 = jnp.stack([b0, b1, b2, b3], axis=1).reshape(num_seqs, prefix_pad, width)
        return lax.bitcast_convert_type(u8, jnp.float8_e4m3fn)

    return _unpack_words(nope_words, _NOPE_DIM), _unpack_words(rope_words, _ROPE_DIM)


def mla_swa_window_lse_merge_reference(
    ql_nope: jax.Array,  # [T, H, 512]
    q_pe: jax.Array,  # [T, H, 64]
    kv_c_normed: jax.Array,  # fp8[T, 512]
    k_pe: jax.Array,  # fp8[T, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    prefix_out: jax.Array,  # [T, H, 512]
    prefix_lse: jax.Array,  # f32[T, H]
    seq_lens: jax.Array,  # i32[S]
    block_tables: jax.Array,  # i32[S * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[S + 1]
    distribution: jax.Array,  # i32[3]
    *,
    window_size: int = 128,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    cache_layout: str = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
    return_lse: bool = False,
    merge_enabled: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Pure-JAX CPU-runnable golden reference for ``sparse_mla_swa_window_lse_merge``.

    Uses the exact same prefix index builder, tile schedule, causal+window mask,
    and fused online LSE merge algebra as the TPU Pallas kernel.
    """
    num_tokens, num_heads, _ = ql_nope.shape
    num_seq_slots = seq_lens.shape[0]
    num_seqs = distribution[2]
    prefix_pad = align_to(window_size, 128)
    bq = select_swa_bq(num_tokens, prefix_pad)

    if cache_layout == sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT:
        page_size = cache_kv_nope.shape[1] * 8 // 9
    else:
        page_size = cache_kv_nope.shape[1]
    total_num_pages = cache_kv_nope.shape[0]

    prefix_phys = build_swa_prefix_indices(
        seq_lens,
        cu_q_lens,
        block_tables,
        num_seqs,
        window_size=window_size,
        prefix_pad=prefix_pad,
        padded_num_seqs=num_seq_slots,
        page_size=page_size,
        total_num_pages=total_num_pages,
    )
    pref_nope_all, pref_rope_all = _unpack_prefix_cache_cpu(
        cache_kv_nope, cache_kv_rope, prefix_phys, cache_layout
    )
    tile_seq, tile_q_start, tile_q_len, num_live_tiles = build_swa_tile_schedule(
        cu_q_lens, num_seqs, num_tokens=num_tokens, bq=bq
    )

    out_acc = prefix_out
    lse_acc = prefix_lse.astype(jnp.float32)

    eff_tiles = (
        jnp.where(jnp.asarray(merge_enabled, jnp.bool_), num_live_tiles, jnp.int32(0))
        if merge_enabled is not None
        else num_live_tiles
    )

    def _body(pid, carry):
        out_buf, lse_buf = carry
        s = tile_seq[pid]
        q_start = tile_q_start[pid]
        t_len = tile_q_len[pid]
        seq_q_start = cu_q_lens[s]
        seq_q_len = cu_q_lens[s + 1] - seq_q_start
        prefix_len = seq_lens[s] - seq_q_len
        local_q_off = q_start - seq_q_start
        use_prefix = local_q_off < prefix_pad
        bkv = 2 * prefix_pad

        curr_start = jnp.where(
            use_prefix, seq_q_start, seq_q_start + local_q_off - prefix_pad
        )
        curr_len = jnp.where(use_prefix, local_q_off + t_len, prefix_pad + t_len)

        curr_n_pad = jnp.pad(kv_c_normed, ((0, bkv), (0, 0)))
        curr_r_pad = jnp.pad(k_pe, ((0, bkv), (0, 0)))

        def _with_p():
            cn = lax.dynamic_slice(curr_n_pad, (curr_start, 0), (prefix_pad, _NOPE_DIM))
            cr = lax.dynamic_slice(curr_r_pad, (curr_start, 0), (prefix_pad, _ROPE_DIM))
            return (
                jnp.concatenate([pref_nope_all[s], cn], axis=0),
                jnp.concatenate([pref_rope_all[s], cr], axis=0),
                prefix_len - prefix_pad,
                prefix_pad + curr_len,
            )

        def _no_p():
            cn = lax.dynamic_slice(curr_n_pad, (curr_start, 0), (bkv, _NOPE_DIM))
            cr = lax.dynamic_slice(curr_r_pad, (curr_start, 0), (bkv, _ROPE_DIM))
            return cn, cr, prefix_len + local_q_off - prefix_pad, curr_len

        k_n, k_r, k_base, k_valid_end = lax.cond(use_prefix, _with_p, _no_p)
        k_col = jnp.arange(bkv, dtype=jnp.int32)
        k_pos = k_base + k_col
        k_valid = (k_pos >= 0) & (k_col < k_valid_end)
        k_n_f32 = jnp.where(k_valid[:, None], k_n.astype(jnp.float32), 0.0)
        k_r_f32 = jnp.where(k_valid[:, None], k_r.astype(jnp.float32), 0.0)

        qn_pad = jnp.pad(ql_nope, ((0, bq), (0, 0), (0, 0)))
        qp_pad = jnp.pad(q_pe, ((0, bq), (0, 0), (0, 0)))
        oa_pad = jnp.pad(out_buf, ((0, bq), (0, 0), (0, 0)))
        la_pad = jnp.pad(lse_buf, ((0, bq), (0, 0)), constant_values=-jnp.inf)

        qn = lax.dynamic_slice(qn_pad, (q_start, 0, 0), (bq, num_heads, _NOPE_DIM))
        qp = lax.dynamic_slice(qp_pad, (q_start, 0, 0), (bq, num_heads, _ROPE_DIM))
        oa = lax.dynamic_slice(oa_pad, (q_start, 0, 0), (bq, num_heads, _NOPE_DIM))
        la = lax.dynamic_slice(la_pad, (q_start, 0), (bq, num_heads))

        s_mat = (
            jnp.einsum(
                "thd,md->thm",
                qn.astype(jnp.float32),
                k_n_f32,
                precision=lax.Precision.HIGHEST,
            )
            + jnp.einsum(
                "thd,md->thm",
                qp.astype(jnp.float32),
                k_r_f32,
                precision=lax.Precision.HIGHEST,
            )
        ) * (sm_scale * k_scale)

        q_pos = prefix_len + local_q_off + jnp.arange(bq, dtype=jnp.int32)
        keep = k_valid[None, :] & (
            (q_pos[:, None] - k_pos[None, :]).astype(jnp.uint32)
            < jnp.uint32(window_size)
        )
        s_mat = jnp.where(keep[:, None, :], s_mat, jnp.finfo(jnp.float32).min)

        m_b = jnp.max(s_mat, axis=-1)
        p = jnp.exp(s_mat - m_b[:, :, None])
        l_b = jnp.sum(p, axis=-1)
        pv_b = (
            jnp.einsum("thm,md->thd", p, k_n_f32, precision=lax.Precision.HIGHEST)
            * k_scale
        )
        lse_b = m_b + jnp.log(l_b)

        finite_a = jnp.isfinite(la)
        safe_la = jnp.where(finite_a, la, -jnp.inf)
        m_ab = jnp.maximum(safe_la, lse_b)
        alpha_a = jnp.where(finite_a, jnp.exp(safe_la - m_ab), 0.0)
        alpha_b = jnp.exp(m_b - m_ab)
        denom = alpha_a + alpha_b * l_b

        merged = (
            alpha_a[:, :, None] * oa.astype(jnp.float32) + alpha_b[:, :, None] * pv_b
        ) / denom[:, :, None]
        merged_lse = m_ab + jnp.log(denom)

        tok_idx = jnp.arange(num_tokens, dtype=jnp.int32)
        in_tile = (tok_idx >= q_start) & (tok_idx < q_start + t_len)
        rel = jnp.clip(tok_idx - q_start, 0, bq - 1)
        out_buf = jnp.where(
            in_tile[:, None, None], merged.astype(ql_nope.dtype)[rel], out_buf
        )
        lse_buf = jnp.where(in_tile[:, None], merged_lse[rel], lse_buf)
        return out_buf, lse_buf

    out_acc, lse_acc = lax.fori_loop(0, eff_tiles, _body, (out_acc, lse_acc))
    if return_lse:
        return out_acc, lse_acc
    return out_acc


@functools.partial(
    jax.jit,
    static_argnames=(
        "window_size",
        "sm_scale",
        "k_scale",
        "cache_layout",
        "vmem_limit_bytes",
        "return_lse",
        "sparsecore_gather_ring_slots",
        "bq_override",
    ),
)
def sparse_mla_swa_window_lse_merge(
    ql_nope: jax.Array,  # [T, H, 512] bf16/f32
    q_pe: jax.Array,  # [T, H, 64] bf16/f32
    kv_c_normed: jax.Array,  # fp8[T, 512]
    k_pe: jax.Array,  # fp8[T, 64]
    cache_kv_nope: jax.Array,  # Pre-update Cycle 1 KV cache (unified or split NOPE)
    cache_kv_rope: jax.Array | None,  # None for unified, else split ROPE cache
    prefix_out: jax.Array,  # [T, H, 512] Bank A output
    prefix_lse: jax.Array,  # f32[T, H] Bank A log-sum-exp
    seq_lens: jax.Array,  # i32[S] total KV lengths (incl. current step)
    block_tables: jax.Array,  # i32[S * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[S + 1]
    distribution: jax.Array,  # i32[3]
    *,
    window_size: int = 128,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    cache_layout: str = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    return_lse: bool = False,
    sparsecore_gather_ring_slots: int = 0,
    merge_enabled: jax.Array | None = None,
    bq_override: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Fused Bank B SWA-``window_size`` attention + online LSE merge into Bank A.

    Reads ONLY the ``<= window_size - 1`` cached prefix tokens per active
    sequence from Cycle 1's pre-update KV cache (``cache_kv_nope`` /
    ``cache_kv_rope``) and uses ``(kv_c_normed, k_pe)`` directly for the current
    chunk. Therefore this function has NO dependency on the current step's KV
    cache scatter and can overlap with SparseCore scatter execution.
    """
    if cache_layout not in (
        sparse_mla_kernel.TENSORCORE_CACHE_LAYOUT,
        sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT,
        sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
    ):
        raise ValueError(f"Unsupported cache_layout={cache_layout!r}")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")

    unified_sc = cache_layout == sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    sparsecore_layout = (
        cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT or unified_sc
    )

    num_tokens, num_q_heads, nope_dim = ql_nope.shape
    assert nope_dim == _NOPE_DIM, f"Expected nope_dim={_NOPE_DIM}, got {nope_dim}"
    assert q_pe.shape == (num_tokens, num_q_heads, _ROPE_DIM), (
        f"Expected q_pe shape {(num_tokens, num_q_heads, _ROPE_DIM)}, got {q_pe.shape}"
    )
    assert q_pe.dtype == ql_nope.dtype
    assert prefix_out.shape == ql_nope.shape and prefix_out.dtype == ql_nope.dtype
    assert prefix_lse.shape == (num_tokens, num_q_heads)
    assert kv_c_normed.shape == (num_tokens, _NOPE_DIM)
    assert k_pe.shape == (num_tokens, _ROPE_DIM)

    q_packing = sparse_mla_kernel.get_dtype_packing(ql_nope.dtype)
    if num_q_heads % q_packing != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by dtype packing "
            f"({q_packing})"
        )

    if unified_sc:
        if cache_kv_rope is not None:
            raise ValueError("unified sparsecore layout expects cache_kv_rope=None")
        page_size = cache_kv_nope.shape[1] * 8 // 9
    else:
        assert cache_kv_rope is not None
        page_size = cache_kv_nope.shape[1]
    total_num_pages = cache_kv_nope.shape[0]

    prefix_pad = align_to(window_size, 128)
    bq = (
        bq_override
        if bq_override is not None
        else select_swa_bq(num_tokens, prefix_pad)
    )
    if prefix_pad % bq != 0:
        raise ValueError(f"bq ({bq}) must divide prefix_pad ({prefix_pad})")
    bkv = 2 * prefix_pad

    num_seq_slots = seq_lens.shape[0]
    num_seqs = distribution[2]

    if sparsecore_layout:
        tpu_info = pltpu.get_tpu_info()
        sc_info = tpu_info.sparse_core if tpu_info is not None else None
        num_owners = (
            sc_info.num_cores * sc_info.num_subcores
            if sc_info is not None
            else native_sc_gather.NUM_CORES * native_sc_gather.NUM_SUBCORES
        )
        min_gather_rows = num_owners * native_sc_gather.OCCURRENCES_PER_ATOM
        seqs_align = max(1, cdiv(min_gather_rows, prefix_pad))
        padded_num_seqs = align_to(num_seq_slots, seqs_align)
    else:
        padded_num_seqs = num_seq_slots

    prefix_physical_idx = build_swa_prefix_indices(
        seq_lens,
        cu_q_lens,
        block_tables,
        num_seqs,
        window_size=window_size,
        prefix_pad=prefix_pad,
        padded_num_seqs=padded_num_seqs,
        page_size=page_size,
        total_num_pages=total_num_pages,
    )

    merge_flag = (
        jnp.asarray(merge_enabled, jnp.bool_)
        if merge_enabled is not None
        else jnp.asarray(True, jnp.bool_)
    )
    num_live_prefix = jnp.where(
        merge_flag,
        jnp.maximum(num_seqs, 0) * jnp.int32(prefix_pad),
        jnp.int32(0),
    )

    if sparsecore_layout:
        gathered_nope, gathered_rope = native_sc_gather.dsa_gather_native_sc(
            cache_kv_nope,
            cache_kv_rope,
            prefix_physical_idx,
            out_size=padded_num_seqs * prefix_pad,
            atoms_per_batch=1,
            wait_mode="overlap_rope",
            serve_pipelined=True,
            ring_slots=sparsecore_gather_ring_slots,
            num_live_indices=num_live_prefix,
            live_multiple=prefix_pad,
            pack_rope_p64=False,
        )
        prefix_nope_buf = gathered_nope.reshape(padded_num_seqs, prefix_pad, 128)
        prefix_rope_buf = gathered_rope.reshape(
            padded_num_seqs, prefix_pad // native_sc_gather.ROPE_PACKING, 128
        )
    else:
        assert cache_kv_rope is not None
        gathered_nope, gathered_rope = dsa_gather.dsa_gather(
            cache_kv_nope,
            cache_kv_rope,
            prefix_physical_idx.reshape(-1),
            num_valid_indices=num_live_prefix,
        )
        # Pack TC-gathered NOPE into the exact u32[S_pad, P, 128] word layout
        # so the Pallas kernel uses one unified zero-bloat bkv_nope buffer.
        tc_nope_fp8 = lax.bitcast_convert_type(
            gathered_nope.reshape(-1, _NOPE_DIM), jnp.float8_e4m3fn
        )
        prefix_nope_buf = kv_cache_utils.pack_tokens(tc_nope_fp8, _NOPE_DIM).reshape(
            padded_num_seqs, prefix_pad, 128
        )
        prefix_rope_buf = gathered_rope.reshape(padded_num_seqs, prefix_pad, -1)

    # Zero-bloat 2D HBM formats for current-chunk KV:
    # - curr_nope_u32: u32[T, 128] (exact SC word format shared with scatter_unified,
    #   0% padding, merges directly into bkv_nope_x2 alongside prefix_nope_buf).
    # - curr_rope_f32: f32[T, 128] (0% padding on (8, 128) tiles, row-granular DMA).
    curr_nope_u32 = kv_cache_utils.pack_tokens(kv_c_normed, _NOPE_DIM)
    curr_rope_f32 = jnp.pad(
        k_pe.astype(jnp.float32),
        ((0, 0), (0, 128 - _ROPE_DIM)),
    )

    # Align LSE lane dim to 128 so dynamic row-granular HBM DMA works for any
    # ragged q_start / t_len (matching mla_swa.py).
    num_l_heads = align_to(num_q_heads, 128)
    lse_vmem_rows = max(bq, 8)
    lse_in = prefix_lse.astype(jnp.float32)
    if num_l_heads != num_q_heads:
        lse_in = jnp.pad(
            lse_in,
            ((0, 0), (0, num_l_heads - num_q_heads)),
            constant_values=-jnp.inf,
        )

    tile_seq, tile_q_start, tile_q_len, num_live_tiles = build_swa_tile_schedule(
        cu_q_lens, num_seqs, num_tokens=num_tokens, bq=bq
    )
    grid_tiles = jnp.where(merge_flag, num_live_tiles, jnp.int32(0))

    scalar_prefetches = (
        tile_seq,
        tile_q_start,
        tile_q_len,
        seq_lens,
        cu_q_lens,
        jnp.zeros((2,), jnp.int32),  # sem_ids
        jnp.zeros((4,), jnp.int32),  # bo_meta
    )
    num_prefetch = len(scalar_prefetches)

    in_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),  # ql_nope
        pl.BlockSpec(memory_space=pltpu.HBM),  # q_pe
        pl.BlockSpec(memory_space=pltpu.HBM),  # curr_nope_u32
        pl.BlockSpec(memory_space=pltpu.HBM),  # curr_rope_f32
        pl.BlockSpec(memory_space=pltpu.HBM),  # prefix_nope_buf
        pl.BlockSpec(memory_space=pltpu.HBM),  # prefix_rope_buf
        pl.BlockSpec(memory_space=pltpu.HBM),  # prefix_out (aliased -> out)
        pl.BlockSpec(memory_space=pltpu.HBM),  # lse_in (aliased if return_lse)
    ]
    out_specs: Any = (
        [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        if return_lse
        else pl.BlockSpec(memory_space=pltpu.HBM)
    )
    out_shape: Any = (
        [
            jax.ShapeDtypeStruct(prefix_out.shape, prefix_out.dtype),
            jax.ShapeDtypeStruct(lse_in.shape, lse_in.dtype),
        ]
        if return_lse
        else jax.ShapeDtypeStruct(prefix_out.shape, prefix_out.dtype)
    )
    input_output_aliases = (
        {num_prefetch + 6: 0, num_prefetch + 7: 1}
        if return_lse
        else {num_prefetch + 6: 0}
    )

    scratch_shapes: list[Any] = [
        pltpu.VMEM((2, bq, num_q_heads, _NOPE_DIM), ql_nope.dtype),  # bq_nope_x2
        pltpu.VMEM((2, bq, num_q_heads, _ROPE_DIM), q_pe.dtype),  # bq_pe_x2
        pltpu.VMEM((2, bq, num_q_heads, _NOPE_DIM), prefix_out.dtype),  # bpref_out_x2
        pltpu.VMEM((2, lse_vmem_rows, num_l_heads), jnp.float32),  # bpref_lse_x2
        pltpu.VMEM((2, bq, num_q_heads, _NOPE_DIM), prefix_out.dtype),  # bo_x2
    ]
    if return_lse:
        scratch_shapes.append(
            pltpu.VMEM((2, lse_vmem_rows, num_l_heads), jnp.float32)  # blse_out_x2
        )
    q_chunk = 16 if bq >= 16 and bq % 16 == 0 else bq
    scratch_shapes.extend(
        [
            pltpu.VMEM((2, bkv, 128), jnp.uint32),  # bkv_nope_x2 (unified prefix+curr!)
            pltpu.VMEM((2, bkv, 128), jnp.float32),  # bcurr_rope_x2
            pltpu.VMEM((2, *prefix_rope_buf.shape[1:]), prefix_rope_buf.dtype),
            pltpu.VMEM((q_chunk * num_q_heads,), jnp.float32),  # lse_a_1d_ref
        ]
    )
    if return_lse:
        scratch_shapes.append(
            pltpu.VMEM((q_chunk * num_q_heads,), jnp.float32)  # lse_out_1d_ref
        )
    scratch_shapes.append(pltpu.SemaphoreType.DMA((10 if return_lse else 9, 2)))

    scope_name = (
        f"MLA_SWA_MERGE-{cache_layout}-w_{window_size}-bq_{bq}-bkv_{bkv}"
        f"{'-lse' if return_lse else ''}"
    )
    kernel_fn = functools.partial(
        _swa_window_lse_merge_kernel,
        sm_scale=sm_scale,
        k_scale=k_scale,
        window_size=window_size,
        prefix_pad=prefix_pad,
        bq=bq,
        sparsecore_layout=sparsecore_layout,
        return_lse=return_lse,
    )
    res = jax.named_scope(scope_name)(
        pl.pallas_call(
            kernel_fn,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(grid_tiles,),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            out_shape=out_shape,
            input_output_aliases=input_output_aliases,
            name=scope_name,
        )
    )(
        *scalar_prefetches,
        ql_nope,
        q_pe,
        curr_nope_u32,
        curr_rope_f32,
        prefix_nope_buf,
        prefix_rope_buf,
        prefix_out,
        lse_in,
    )
    if return_lse:
        merged_out, merged_lse = cast(tuple[jax.Array, jax.Array], res)
        return merged_out, merged_lse[:, :num_q_heads]
    return cast(jax.Array, res)

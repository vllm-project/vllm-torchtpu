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
"""Fused single-kernel single-softmax Dual-Bank Decode attention for GLM Loop.

Attends Cycle-0's pre-gathered sparse prefix KV (Bank A) and Cycle-1's causal
sliding-window KV (Bank B) inside a single TensorCore Pallas kernel with one
unified online softmax:

- Bank A is consumed directly from Cycle-0's HBM-cached SparseCore gather
  buffers (`g_nope`, `g_rope`, `raw_kv_lens`), preserving zero duplicate
  SparseCore gather and enabling `fast_rows` dual-width DMA under DCP=2.
- Bank B is unpacked **once per active sequence** in the kernel prologue
  overlapped with Batch 0's Bank A DMA: each sequence fetches its aligned
  64-token chunks once (72 physical rows per chunk) and unpacks them once
  into FP8 VMEM (`fp8[max_num_seqs, win_tokens, 640]`, ~1.28 MiB).
- Inside the top-level pipelined Bank A loop, each query computes QK over
  both Bank A and its sequence's VMEM-resident Bank B in a single unified
  online softmax (`m = max(m_a, m_b)`, `l = l_a + l_b`, `pv = pv_a + pv_b`),
  overlapping Bank B MXU/VPU work behind the next batch's Bank A HBM DMA
  and writing the final `(out, lse)` once to HBM.
- Under DCP > 1, a runtime scalar flag (`include_window`) predicates Bank B
  DMA/unpack in the prologue and Bank B score validity in the unified
  softmax so `dcp_rank == 0` includes Bank B while `dcp_rank != 0` gives
  Bank B zero weight — with zero `stablehlo.case` (`jax.lax.cond`) in XLA
  HLO and identical compiled graphs across all DCP peers.
"""

from __future__ import annotations

import functools
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.ragged_addressing import _row_positions
from vllm_torchtpu.kernels.mla.sparse import (
    kernel as sparse_mla_kernel,
)
from vllm_torchtpu.kernels.mla.sparse import (
    native_sc_gather,
    tuned_block_sizes,
)

_NOPE_DIM = 512
_ROPE_DIM = 64
_HEAD_DIM_PADDED = 640
_CHUNK_TOKENS = 64
# 64 tokens * 144 words/token / 128 words/row = 72 physical rows (= 9 * 8).
# Every 64-token chunk is strictly 8-row aligned in HBM and VMEM.
_CHUNK_PHYS_ROWS = 72
_GROUPS_PER_CHUNK = 8
# For T <= 64 and W = 128, every sequence's union causal window spans at most
# 127 + 64 = 191 tokens, which fits in 4 aligned 64-token chunks (256 tokens)
# for every possible alignment.
_MAX_DECODE_TOKENS = 64
_MAX_DECODE_SEQS = 16
_DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
_F32_MIN = float(jnp.finfo(jnp.float32).min)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_to(x: int, a: int) -> int:
    return _cdiv(x, a) * a


def _largest_divisor(x: int, cap: int) -> int:
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


def _max_seq_chunks(window_size: int, num_tokens: int) -> int:
    """Maximum 64-token chunks spanning one sequence's union causal window."""
    span = window_size - 1 + min(num_tokens, _MAX_DECODE_TOKENS)
    return _cdiv(span + _CHUNK_TOKENS - 1, _CHUNK_TOKENS)


def can_use_fused_dual_bank_decode(
    ql_nope: jax.Array | jax.ShapeDtypeStruct,
    q_pe: jax.Array | jax.ShapeDtypeStruct,
    kv_cache: jax.Array | jax.ShapeDtypeStruct,
    g_nope: jax.Array | jax.ShapeDtypeStruct,
    g_rope: jax.Array | jax.ShapeDtypeStruct,
    *,
    page_size: int,
    window_size: int,
    max_num_seqs: int = 8,
    max_tokens: int = _MAX_DECODE_TOKENS,
) -> bool:
    """Static trace-time eligibility check for fused dual-bank decode."""
    if (
        window_size <= 0
        or window_size % _CHUNK_TOKENS != 0
        or page_size < window_size
        or page_size % _CHUNK_TOKENS != 0
        or max_num_seqs <= 0
        or max_num_seqs > _MAX_DECODE_SEQS
    ):
        return False
    if ql_nope.ndim != 3 or q_pe.ndim != 3:
        return False
    num_tokens, num_heads, nope_dim = ql_nope.shape
    if (
        num_tokens <= 0
        or num_tokens > max_tokens
        or nope_dim != _NOPE_DIM
        or q_pe.shape != (num_tokens, num_heads, _ROPE_DIM)
        or ql_nope.dtype != q_pe.dtype
        or num_heads % 8 != 0
        or not sparse_mla_kernel.supports_split_q(
            cast(jax.Array, ql_nope), cast(jax.Array, q_pe)
        )
    ):
        return False
    expected_phys_rows = page_size * 9 // 8
    if (
        kv_cache.ndim != 3
        or kv_cache.dtype != jnp.uint32
        or kv_cache.shape[1:] != (expected_phys_rows, 128)
    ):
        return False
    if g_nope.ndim != 3 or g_nope.dtype != jnp.uint32:
        return False
    if g_nope.shape[0] != num_tokens or g_nope.shape[2] != 128:
        return False
    topk = g_nope.shape[1]
    if topk <= 0 or topk % native_sc_gather.ROPE_PACKING != 0:
        return False
    valid_rope_rows = (
        topk // native_sc_gather.ROPE_PACKING,
        topk // native_sc_gather.ROPE_PACKING_P64,
    )
    return (
        g_rope.ndim == 3
        and g_rope.dtype == jnp.uint32
        and g_rope.shape[0] == num_tokens
        and g_rope.shape[1] in valid_rope_rows
        and g_rope.shape[2] == 128
    )


def prepare_seq_window_descriptors(
    num_tokens: int,
    seq_lens: jax.Array,  # i32[max_num_seqs]
    block_tables: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    query_start_loc: jax.Array,  # i32[max_num_seqs + 1]
    request_distribution: jax.Array,  # i32[3]
    *,
    num_pages: int,
    page_size: int,
    window_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Precompute per-sequence Bank B chunk DMA descriptors and per-token bounds.

    Returns:
      - ``seq_win_pages``: ``i32[max_num_seqs, max_chunks]``
      - ``seq_win_rows``: ``i32[max_num_seqs, max_chunks]``
      - ``seq_win_bounds``: ``i32[max_num_seqs, 2]`` (union ``[min_off, max_off)``)
      - ``tok_seq_id``: ``i32[num_tokens]``
      - ``tok_win_bounds``: ``i32[2, num_tokens]`` (causal ``[start_off, end_off)``)
      - ``valid_tok``: ``bool[num_tokens]``
    """
    max_num_seqs = seq_lens.shape[0]
    max_chunks = _max_seq_chunks(window_size, num_tokens)
    chunks_per_page = page_size // _CHUNK_TOKENS
    num_seqs = request_distribution[2]

    seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_len_s = jnp.maximum(query_start_loc[1:] - query_start_loc[:-1], jnp.int32(0))
    seq_active = (seq_idx < num_seqs) & (q_len_s > 0) & (seq_lens > 0)
    pos_last = jnp.where(seq_active, seq_lens - jnp.int32(1), jnp.int32(0))
    pos_first = jnp.where(
        seq_active,
        jnp.maximum(jnp.int32(0), seq_lens - q_len_s),
        jnp.int32(0),
    )
    seq_win_start = jnp.maximum(jnp.int32(0), pos_first - jnp.int32(window_size - 1))
    seq_first_chunk = jnp.where(
        seq_active, seq_win_start // _CHUNK_TOKENS, jnp.int32(0)
    )
    seq_last_chunk = jnp.where(seq_active, pos_last // _CHUNK_TOKENS, jnp.int32(0))

    bt_2d = block_tables.reshape(max_num_seqs, -1)
    pages_per_seq = bt_2d.shape[1]
    c_offsets = jnp.arange(max_chunks, dtype=jnp.int32)[None, :]
    c_idx = jnp.minimum(seq_first_chunk[:, None] + c_offsets, seq_last_chunk[:, None])
    log_page = jnp.clip(c_idx // chunks_per_page, 0, pages_per_seq - 1)
    phys_page = bt_2d[seq_idx[:, None], log_page]
    phys_page = jnp.where(
        seq_active[:, None],
        jnp.clip(phys_page, 0, max(num_pages - 1, 0)),
        jnp.int32(0),
    )
    phys_row = jnp.where(
        seq_active[:, None],
        (c_idx % chunks_per_page) * _CHUNK_PHYS_ROWS,
        jnp.int32(0),
    )

    seq_min_off = jnp.where(
        seq_active, seq_win_start - seq_first_chunk * _CHUNK_TOKENS, jnp.int32(0)
    )
    seq_max_off = jnp.where(
        seq_active,
        pos_last + jnp.int32(1) - seq_first_chunk * _CHUNK_TOKENS,
        jnp.int32(0),
    )
    seq_win_bounds = jnp.stack(
        [seq_min_off.astype(jnp.int32), seq_max_off.astype(jnp.int32)], axis=1
    )

    _, seq_id, pos, valid = _row_positions(
        num_tokens, seq_lens, query_start_loc, num_seqs=num_seqs
    )
    valid_pos = valid & (pos >= 0)
    safe_pos = jnp.where(valid_pos, pos, jnp.int32(0))
    tok_win_start = jnp.maximum(jnp.int32(0), safe_pos - jnp.int32(window_size - 1))
    tok_base = seq_first_chunk[seq_id] * _CHUNK_TOKENS
    tok_start_off = jnp.where(valid_pos, tok_win_start - tok_base, jnp.int32(0))
    tok_end_off = jnp.where(valid_pos, safe_pos + jnp.int32(1) - tok_base, jnp.int32(0))
    tok_win_bounds = jnp.stack(
        [tok_start_off.astype(jnp.int32), tok_end_off.astype(jnp.int32)], axis=0
    )
    safe_seq_id = jnp.where(valid_pos, seq_id, jnp.int32(0))
    return (
        phys_page.astype(jnp.int32),
        phys_row.astype(jnp.int32),
        seq_win_bounds,
        safe_seq_id.astype(jnp.int32),
        tok_win_bounds,
        valid_pos,
    )


def _unpack_seq_window_vmem(
    bwin_raw_ref,  # VMEM u32[max_chunks, 72, 128]
    seq_min_off,  # i32 scalar
    seq_max_off,  # i32 scalar
    *,
    max_chunks: int,
) -> jax.Array:
    """Unpack one sequence's ``max_chunks`` 64-token chunks to fp8[N, 640]."""
    win_tokens = max_chunks * _CHUNK_TOKENS
    sublane_8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    a_list: list[jax.Array] = []
    b_list: list[jax.Array] = []

    for c in range(max_chunks):
        tiles = [bwin_raw_ref[c, pl.ds(8 * t, 8), :] for t in range(9)]
        a_chunk: list[jax.Array | None] = [None] * _GROUPS_PER_CHUNK
        b_chunk: list[jax.Array | None] = [None] * _GROUPS_PER_CHUNK
        a_chunk[0] = tiles[0]
        b_chunk[7] = tiles[8]
        for d in range(1, _GROUPS_PER_CHUNK):
            shift = 8 - d
            mask_lo = sublane_8 < shift
            r_prev = pltpu.roll(tiles[d - 1], shift, axis=0)
            r_curr = pltpu.roll(tiles[d], shift, axis=0)
            r_next = pltpu.roll(tiles[d + 1], shift, axis=0)
            b_chunk[d - 1] = jnp.where(mask_lo, r_prev, r_curr)
            a_chunk[d] = jnp.where(mask_lo, r_curr, r_next)
        a_list.extend(cast(list[jax.Array], a_chunk))
        b_list.extend(cast(list[jax.Array], b_chunk))

    a_all = jnp.concatenate(a_list, axis=0)  # u32[win_tokens, 128]
    b_all = jnp.concatenate(b_list, axis=0)  # u32[win_tokens, 128]

    sublane = lax.broadcasted_iota(jnp.int32, (win_tokens, 128), 0) & jnp.int32(7)
    lane = lax.broadcasted_iota(jnp.int32, (win_tokens, 128), 1)

    merged_nope = jnp.where(lane >= (sublane << 4), a_all, b_all)
    x = jnp.where(
        (sublane & 1) != 0, pltpu.roll(merged_nope, 128 - 16, axis=1), merged_nope
    )
    x = jnp.where((sublane & 2) != 0, pltpu.roll(x, 128 - 32, axis=1), x)
    nope_u32 = jnp.where((sublane & 4) != 0, pltpu.roll(x, 128 - 64, axis=1), x)

    r = jnp.where((sublane & 1) != 0, pltpu.roll(b_all, 128 - 16, axis=1), b_all)
    r = jnp.where((sublane & 2) != 0, pltpu.roll(r, 128 - 32, axis=1), r)
    rope_u32_16 = jnp.where((sublane & 4) != 0, pltpu.roll(r, 128 - 64, axis=1), r)

    mask_0_16 = lane < 16
    b0 = jnp.where(mask_0_16, rope_u32_16 & jnp.uint32(0xFF), jnp.uint32(0))
    b1 = pltpu.roll(
        jnp.where(mask_0_16, (rope_u32_16 >> 8) & jnp.uint32(0xFF), jnp.uint32(0)),
        16,
        axis=1,
    )
    b2 = pltpu.roll(
        jnp.where(mask_0_16, (rope_u32_16 >> 16) & jnp.uint32(0xFF), jnp.uint32(0)),
        32,
        axis=1,
    )
    b3 = pltpu.roll(
        jnp.where(mask_0_16, rope_u32_16 >> 24, jnp.uint32(0)),
        48,
        axis=1,
    )
    packed_rope = b0 | b1 | b2 | b3

    # Zero out-of-window slots BEFORE FP8 bitcast so unwritten NaN bytes in
    # the KV cache can never enter QK or PV einsums.
    tok_idx = lax.broadcasted_iota(jnp.int32, (win_tokens, 128), 0)
    valid_win = (tok_idx >= seq_min_off) & (tok_idx < seq_max_off)
    nope_u32 = jnp.where(valid_win, nope_u32, jnp.uint32(0))
    packed_rope = jnp.where(valid_win, packed_rope, jnp.uint32(0))

    nope_fp8 = pltpu.bitcast(
        pltpu.bitcast(nope_u32, jnp.uint8).reshape(win_tokens, _NOPE_DIM),
        jnp.float8_e4m3fn,
    )
    rope_u8 = pltpu.bitcast(packed_rope, jnp.uint8).reshape(win_tokens, _NOPE_DIM)
    rope_fp8 = pltpu.bitcast(rope_u8[:, :128], jnp.float8_e4m3fn)
    return jnp.concatenate([nope_fp8, rope_fp8], axis=-1)  # fp8[win_tokens, 640]


def _dual_bank_attention_kernel(
    # Scalar prefetches (SMEM)
    kv_lens_ref,  # i32[T]
    seq_win_pages_ref,  # i32[max_num_seqs, max_chunks]
    seq_win_rows_ref,  # i32[max_num_seqs, max_chunks]
    seq_win_bounds_ref,  # i32[max_num_seqs, 2]
    tok_seq_id_ref,  # i32[T]
    tok_win_bounds_ref,  # i32[2, T]
    control_ref,  # i32[4] (start, end, include_window, num_seqs)
    sem_ids_ref,  # i32[2] (bi_sem_idx, bo_sem_idx)
    # HBM inputs
    q_hbm_ref,  # bf16[T, H, 512] (aliased with o_hbm_ref)
    q_pe_hbm_ref,  # bf16[T, H, 64]
    cache_kv_nope_hbm_ref,  # u32[T, topk, 128] (Bank A gathered NOPE)
    cache_kv_rope_hbm_ref,  # u32[T, topk // rope_pack, 128] (Bank A gathered ROPE)
    win_kv_cache_hbm_ref,  # u32[num_pages, phys_rows_per_page, 128] (Bank B cache)
    _lse_in_hbm_ref,  # f32[T, H] (aliased with lse_hbm_ref; never read)
    # HBM outputs
    o_hbm_ref,  # bf16[T, H, 512]
    lse_hbm_ref,  # f32[T, H]
    # VMEM scratch
    bkv_nope_x2_ref,  # u32[2, bsz, topk, 128]
    bkv_rope_x2_ref,  # u32[2, bsz, topk // rope_pack, 128]
    bwin_raw_x2_ref,  # u32[2, max_chunks, 72, 128]
    bwin_kv_ref,  # fp8[max_num_seqs, win_tokens, 640]
    bq_x2_ref,  # bf16[2, bsz, H, 512]
    bq_pe_x2_ref,  # bf16[2, bsz, H, 64]
    bo_x2_ref,  # bf16[2, bsz, H, 512]
    blse_x2_ref,  # f32[2, bsz, H]
    sems,  # DMA[6, 2]: bankA_nope, q, o, bankA_rope, lse, bankB_seq
    *,
    sm_scale: float,
    k_scale: float,
    batch_size: int,
    max_chunks: int,
    fast_rows: int | None,
):
    del _lse_in_hbm_ref
    _, num_q_heads, o_dim = q_hbm_ref.shape
    head_dim = _HEAD_DIM_PADDED
    bkv_sz = cache_kv_nope_hbm_ref.shape[1]
    prefix_rows = bkv_sz if fast_rows is None else fast_rows
    q_dtype = q_hbm_ref.dtype
    win_tokens = max_chunks * _CHUNK_TOKENS
    is_p64 = (
        cache_kv_rope_hbm_ref.shape[1] == bkv_sz // native_sc_gather.ROPE_PACKING_P64
    )
    rope_pack = (
        native_sc_gather.ROPE_PACKING_P64 if is_p64 else native_sc_gather.ROPE_PACKING
    )
    eff_scale = float(sm_scale * k_scale)
    f32_min = jnp.float32(_F32_MIN)
    independent_qk = tuned_block_sizes.supports_independent_qk(
        batch_size=batch_size,
        topk=bkv_sz,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        q_bytes=q_dtype.itemsize,
    )

    start_seq_idx = control_ref[0]
    end_seq_idx = control_ref[1]
    include_window = control_ref[2]
    num_seqs = control_ref[3]
    win_active = (include_window != 0) & (num_seqs > 0)

    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
    batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def fits_prefix(seq_idx_start):
        longest = kv_lens_ref[seq_idx_start]
        for i in range(1, batch_size):
            longest = jnp.maximum(longest, kv_lens_ref[seq_idx_start + i])
        return longest <= prefix_rows

    def _fetch_bkv_a(seq_idx_start, bi_sem_idx, *, wait=False):
        sem_nope = sems.at[0, bi_sem_idx]
        sem_rope = sems.at[3, bi_sem_idx]
        bkv_nope_vmem = bkv_nope_x2_ref.at[bi_sem_idx, :]
        bkv_rope_vmem = bkv_rope_x2_ref.at[bi_sem_idx, :]
        page_idx_start = seq_idx_start - start_seq_idx

        if prefix_rows < bkv_sz:

            def transfer(rows):
                for hbm, vmem, sem, n in (
                    (cache_kv_nope_hbm_ref, bkv_nope_vmem, sem_nope, rows),
                    (
                        cache_kv_rope_hbm_ref,
                        bkv_rope_vmem,
                        sem_rope,
                        rows // rope_pack,
                    ),
                ):
                    block = pl.ds(0, n)
                    src = hbm.at[pl.ds(page_idx_start, batch_size), block]
                    dst = vmem.at[:, block]
                    _async_copy(src, dst, sem, wait)

            short = fits_prefix(seq_idx_start)
            pl.when(short)(functools.partial(transfer, prefix_rows))
            pl.when(jnp.logical_not(short))(functools.partial(transfer, bkv_sz))
            return

        if not wait:
            _async_copy(
                cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_nope_vmem,
                sem_nope,
                False,
            )
            _async_copy(
                cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
                bkv_rope_vmem,
                sem_rope,
                False,
            )
        else:
            _async_copy(bkv_nope_vmem, bkv_nope_vmem, sem_nope, True)
            _async_copy(bkv_rope_vmem, bkv_rope_vmem, sem_rope, True)

    def _fetch_seq_win(seq_idx, slot, *, wait=False):
        sem_win = sems.at[5, slot]
        for c in range(max_chunks):
            dst = bwin_raw_x2_ref.at[slot, c]
            if not wait:
                p = seq_win_pages_ref[seq_idx, c]
                r = seq_win_rows_ref[seq_idx, c]
                _async_copy(
                    win_kv_cache_hbm_ref.at[p, pl.ds(r, _CHUNK_PHYS_ROWS)],
                    dst,
                    sem_win,
                    False,
                )
            else:
                _async_copy(dst, dst, sem_win, True)

    def _unpack_all_seq_windows():
        """Double-buffered DMA + FP8 unpack for all active sequences in prologue."""
        _fetch_seq_win(jnp.int32(0), jnp.int32(0), wait=False)

        def seq_body(s, _):
            slot = lax.rem(s, 2)
            next_s = s + 1

            @pl.when(next_s < num_seqs)
            def _prefetch_next_seq():
                _fetch_seq_win(next_s, 1 - slot, wait=False)

            _fetch_seq_win(s, slot, wait=True)
            bwin_kv_ref.at[s][...] = _unpack_seq_window_vmem(
                bwin_raw_x2_ref.at[slot],
                seq_win_bounds_ref[s, 0],
                seq_win_bounds_ref[s, 1],
                max_chunks=max_chunks,
            )
            return 0

        lax.fori_loop(0, num_seqs, seq_body, 0)

    def _fetch_bq(seq_idx_start, bi_sem_idx, *, wait=False):
        sem = sems.at[1, bi_sem_idx]
        bq_vmem = bq_x2_ref.at[bi_sem_idx, :]
        bq_pe_vmem = bq_pe_x2_ref.at[bi_sem_idx, :]
        if not wait:
            _async_copy(
                q_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], bq_vmem, sem, False
            )
            _async_copy(
                q_pe_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                bq_pe_vmem,
                sem,
                False,
            )
        else:
            _async_copy(bq_vmem, bq_vmem, sem, True)
            _async_copy(bq_pe_vmem, bq_pe_vmem, sem, True)

    def _send_bo_lse(seq_idx_start, bo_sem_idx, *, wait=False):
        sem_o = sems.at[2, bo_sem_idx]
        sem_lse = sems.at[4, bo_sem_idx]
        bo_vmem = bo_x2_ref.at[bo_sem_idx, :]
        blse_vmem = blse_x2_ref.at[bo_sem_idx, :]
        if not wait:
            _async_copy(
                bo_vmem, o_hbm_ref.at[pl.ds(seq_idx_start, batch_size)], sem_o, False
            )
            _async_copy(
                blse_vmem,
                lse_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
                sem_lse,
                False,
            )
        else:
            _async_copy(bo_vmem, bo_vmem, sem_o, True)
            _async_copy(blse_vmem, blse_vmem, sem_lse, True)

    def load_bq(bi_sem_idx, batch_idx):
        q = jnp.concatenate(
            [
                bq_x2_ref.at[bi_sem_idx, batch_idx][...],
                bq_pe_x2_ref.at[bi_sem_idx, batch_idx][...],
            ],
            axis=-1,
        )
        if q.shape[-1] < head_dim:
            q = jnp.pad(q, ((0, 0), (0, head_dim - q.shape[-1])))
        return q

    def load_bkv_a(bi_sem_idx, batch_idx, kv_len_a, rows):
        nope_ref = bkv_nope_x2_ref.at[bi_sem_idx, batch_idx]
        rope_ref = bkv_rope_x2_ref.at[bi_sem_idx, batch_idx]
        if rows < bkv_sz:
            nope_ref = nope_ref.at[pl.ds(0, rows)]
            rope_ref = rope_ref.at[pl.ds(0, rows // rope_pack)]
        bkv_nope = nope_ref[...]
        row_idx = lax.broadcasted_iota(jnp.int32, bkv_nope.shape, 0)
        bkv_nope = jnp.where(row_idx < kv_len_a, bkv_nope, jnp.uint32(0))
        bkv_nope = pltpu.bitcast(
            pltpu.bitcast(bkv_nope, jnp.uint8).reshape(rows, _NOPE_DIM),
            jnp.float8_e4m3fn,
        )
        bkv_rope = rope_ref[...]
        if is_p64:
            q0 = jnp.pad(bkv_rope[:, :64], ((0, 0), (0, 64)))
            q1 = jnp.pad(bkv_rope[:, 64:], ((0, 0), (0, 64)))
            bkv_rope = jnp.stack([q0, q1], axis=1).reshape(
                rows // native_sc_gather.ROPE_PACKING, 128
            )
        bkv_rope = pltpu.bitcast(
            pltpu.bitcast(bkv_rope, jnp.uint8).reshape(rows, 128),
            jnp.float8_e4m3fn,
        )
        return jnp.concatenate([bkv_nope, bkv_rope], axis=-1)

    def store_blse(bo_sem_idx, batch_idx, lse_col):
        eye_shape = (num_q_heads, num_q_heads)
        eye = lax.broadcasted_iota(jnp.int32, eye_shape, 0) == lax.broadcasted_iota(
            jnp.int32, eye_shape, 1
        )
        row = jnp.max(
            jnp.where(eye, jnp.broadcast_to(lse_col, eye_shape), jnp.float32(-jnp.inf)),
            axis=0,
            keepdims=True,
        )
        blse_x2_ref.at[bo_sem_idx][pl.ds(batch_idx, 1), :] = row

    def step1_dual_qk_softmax(q, bkv_a, bkv_b, kv_len_a, win_start, win_end):
        s_a = (
            jnp.einsum("nd,md->nm", q, bkv_a, preferred_element_type=jnp.float32)
            * eff_scale
        )
        span_a = lax.broadcasted_iota(jnp.int32, s_a.shape, 1)
        s_a = jnp.where(span_a < kv_len_a, s_a, f32_min)

        s_b = (
            jnp.einsum("nd,md->nm", q, bkv_b, preferred_element_type=jnp.float32)
            * eff_scale
        )
        span_b = lax.broadcasted_iota(jnp.int32, s_b.shape, 1)
        valid_b = (span_b >= win_start) & (span_b < win_end) & win_active
        s_b = jnp.where(valid_b, s_b, f32_min)

        m = jnp.maximum(
            jnp.max(s_a, axis=1, keepdims=True),
            jnp.max(s_b, axis=1, keepdims=True),
        )
        p_a = jnp.exp(s_a - m)
        p_b = jnp.exp(s_b - m)
        l_sum = jnp.sum(p_a, axis=1, keepdims=True) + jnp.sum(
            p_b, axis=1, keepdims=True
        )
        has_any = (kv_len_a > 0) | ((win_end > win_start) & win_active)
        return p_a, p_b, l_sum, m, has_any

    def step2_dual_pv_and_store(
        bo_sem_idx,
        batch_idx,
        prev_pa,
        prev_pb,
        prev_bkv_a,
        prev_bkv_b,
        prev_l,
        prev_m,
        prev_has_any,
    ):
        pv = jnp.einsum(
            "nm,md->nd",
            prev_pa,
            prev_bkv_a[:, :o_dim],
            preferred_element_type=jnp.float32,
        ) + jnp.einsum(
            "nm,md->nd",
            prev_pb,
            prev_bkv_b[:, :o_dim],
            preferred_element_type=jnp.float32,
        )
        if k_scale != 1.0:
            pv = pv * k_scale
        out = jnp.where(
            prev_has_any,
            pv * pltpu.reciprocal(prev_l, approx=True),
            jnp.float32(0.0),
        ).astype(q_dtype)
        lse_col = jnp.where(
            prev_has_any,
            prev_m + jnp.log(prev_l),
            jnp.float32(-jnp.inf),
        )
        bo_x2_ref.at[bo_sem_idx, batch_idx][...] = out
        store_blse(bo_sem_idx, batch_idx, lse_col)
        return out

    def process():
        bi_sem_idx = sem_ids_ref[0]
        next_seq_idx = batch_start_seq_idx + batch_size
        next_bi_sem_idx = lax.select(bi_sem_idx == 0, 1, 0)

        @pl.when(next_seq_idx < end_seq_idx)
        def prefetch_next():
            sem_ids_ref[0] = next_bi_sem_idx
            _fetch_bq(next_seq_idx, next_bi_sem_idx, wait=False)
            _fetch_bkv_a(next_seq_idx, next_bi_sem_idx, wait=False)

        bo_sem_idx = sem_ids_ref[1]
        sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)

        _fetch_bq(batch_start_seq_idx, bi_sem_idx, wait=True)
        _fetch_bkv_a(batch_start_seq_idx, bi_sem_idx, wait=True)

        @pl.when(pl.program_id(0) >= 2)
        def _wait_prev_send():
            _send_bo_lse(batch_start_seq_idx, bo_sem_idx, wait=True)

        def attend_batch(rows: int):
            prev_pa = None
            prev_pb = None
            prev_bkv_a = None
            prev_bkv_b = None
            prev_l = None
            prev_m = None
            prev_has_any = None
            prev_out = None

            for batch_idx in range(batch_size):
                tok = batch_start_seq_idx + batch_idx
                kv_len_a = kv_lens_ref[tok]
                bkv_a = load_bkv_a(bi_sem_idx, batch_idx, kv_len_a, rows)
                seq_i = lax.select(win_active, tok_seq_id_ref[tok], jnp.int32(0))
                bkv_b = bwin_kv_ref.at[seq_i][...]
                bq = load_bq(bi_sem_idx, batch_idx)
                if prev_out is not None and not independent_qk:
                    bq = jnp.where(prev_out == jnp.inf, prev_out, bq)
                win_start = tok_win_bounds_ref[0, tok]
                win_end = tok_win_bounds_ref[1, tok]
                p_a, p_b, l_sum, m, has_any = step1_dual_qk_softmax(
                    bq, bkv_a, bkv_b, kv_len_a, win_start, win_end
                )

                if prev_pa is not None:
                    assert prev_pb is not None and prev_bkv_a is not None
                    assert prev_bkv_b is not None and prev_l is not None
                    assert prev_m is not None and prev_has_any is not None
                    out = step2_dual_pv_and_store(
                        bo_sem_idx,
                        batch_idx - 1,
                        prev_pa,
                        prev_pb,
                        prev_bkv_a,
                        prev_bkv_b,
                        prev_l,
                        prev_m,
                        prev_has_any,
                    )
                    if not independent_qk:
                        prev_out = jnp.pad(out, ((0, 0), (0, head_dim - o_dim)))

                prev_pa = p_a
                prev_pb = p_b
                prev_bkv_a = bkv_a
                prev_bkv_b = bkv_b
                prev_l = l_sum
                prev_m = m
                prev_has_any = has_any

            assert prev_pa is not None and prev_pb is not None
            assert prev_bkv_a is not None and prev_bkv_b is not None
            assert prev_l is not None and prev_m is not None
            assert prev_has_any is not None
            step2_dual_pv_and_store(
                bo_sem_idx,
                batch_size - 1,
                prev_pa,
                prev_pb,
                prev_bkv_a,
                prev_bkv_b,
                prev_l,
                prev_m,
                prev_has_any,
            )

        if prefix_rows < bkv_sz:
            lax.cond(
                fits_prefix(batch_start_seq_idx),
                lambda: attend_batch(prefix_rows),
                lambda: attend_batch(bkv_sz),
            )
        else:
            attend_batch(bkv_sz)

        _send_bo_lse(batch_start_seq_idx, bo_sem_idx, wait=False)

    # --- Kernel body ---
    @pl.when(batch_start_seq_idx == start_seq_idx)
    def prologue():
        _fetch_bq(batch_start_seq_idx, 0, wait=False)
        _fetch_bkv_a(batch_start_seq_idx, 0, wait=False)

        @pl.when(win_active)
        def _unpack_bank_b_prologue():
            # Overlapped with Batch 0's Bank A DMA into slot 0.
            _unpack_all_seq_windows()

        @pl.when(jnp.logical_not(win_active))
        def _zero_bank_b_slot0():
            # Ensure bwin_kv_ref[0] is finite zero FP8 (never uninitialized
            # VMEM NaN) when Bank B is disabled or num_seqs == 0.
            bwin_kv_ref.at[0][...] = jnp.zeros(
                (win_tokens, head_dim), dtype=jnp.float8_e4m3fn
            )

    process()

    @pl.when(batch_end_seq_idx == end_seq_idx - 1)
    def epilogue():
        _send_bo_lse(0, 0, wait=True)

        @pl.when(pl.num_programs(0) >= 2)
        def _wait_1():
            _send_bo_lse(0, 1, wait=True)


def _unpack_fp8_bands_jax(words: jax.Array) -> jax.Array:
    """Unpack uint32[..., W] byte-banded words into float8_e4m3fn[..., W*4]."""
    bands = [
        ((words >> (8 * i)) & jnp.uint32(0xFF)).astype(jnp.uint8) for i in range(4)
    ]
    return jax.lax.bitcast_convert_type(
        jnp.concatenate(bands, axis=-1), jnp.float8_e4m3fn
    )


def _dual_bank_decode_jax(
    ql_nope: jax.Array,  # [T, H, 512]
    q_pe: jax.Array,  # [T, H, 64]
    g_nope: jax.Array,  # u32[T, topk, 128]
    g_rope: jax.Array,  # u32[T, topk // rope_pack, 128]
    kv_lens_a: jax.Array,  # i32[T]
    win_kv_cache: jax.Array,  # u32[num_pages, phys_rows_per_page, 128]
    seq_win_pages: jax.Array,  # i32[max_num_seqs, max_chunks]
    seq_win_rows: jax.Array,  # i32[max_num_seqs, max_chunks]
    seq_win_bounds: jax.Array,  # i32[max_num_seqs, 2]
    tok_seq_id: jax.Array,  # i32[T]
    tok_win_bounds: jax.Array,  # i32[2, T]
    include_window: jax.Array,  # bool[] or i32[]
    *,
    sm_scale: float,
    k_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX reference matching ``_dual_bank_attention_kernel`` (CPU & golden)."""
    num_tokens = ql_nope.shape[0]
    max_num_seqs, max_chunks = seq_win_pages.shape
    topk = g_nope.shape[1]
    win_tokens = max_chunks * _CHUNK_TOKENS
    eff_scale = float(sm_scale * k_scale)

    span_a = jnp.arange(topk, dtype=jnp.int32)[None, :]
    valid_a = span_a < kv_lens_a[:, None]
    safe_g_nope = jnp.where(valid_a[:, :, None], g_nope, jnp.uint32(0))
    nope_a = _unpack_fp8_bands_jax(safe_g_nope).astype(jnp.float32)

    is_p64 = g_rope.shape[1] == topk // native_sc_gather.ROPE_PACKING_P64
    if is_p64:
        q0 = jnp.pad(g_rope[:, :, :64], ((0, 0), (0, 0), (0, 64)))
        q1 = jnp.pad(g_rope[:, :, 64:], ((0, 0), (0, 0), (0, 64)))
        rope_s128 = jnp.stack([q0, q1], axis=2).reshape(
            num_tokens, topk // native_sc_gather.ROPE_PACKING, 128
        )
    else:
        rope_s128 = g_rope
    rope_u8 = jnp.stack(
        [
            ((rope_s128 >> (8 * b)) & jnp.uint32(0xFF)).astype(jnp.uint8)
            for b in range(4)
        ],
        axis=2,
    ).reshape(num_tokens, topk, 128)
    rope_a_fp8 = jax.lax.bitcast_convert_type(
        rope_u8[:, :, :_ROPE_DIM], jnp.float8_e4m3fn
    )
    rope_a = jnp.where(valid_a[:, :, None], rope_a_fp8.astype(jnp.float32), 0.0)

    row_offs = jnp.arange(_CHUNK_PHYS_ROWS, dtype=jnp.int32)
    raw_chunks = win_kv_cache[
        seq_win_pages[:, :, None],
        seq_win_rows[:, :, None] + row_offs[None, None, :],
    ]
    words_s = raw_chunks.reshape(max_num_seqs, win_tokens, 144)
    span_b = jnp.arange(win_tokens, dtype=jnp.int32)[None, :]
    valid_s = (span_b >= seq_win_bounds[:, 0:1]) & (span_b < seq_win_bounds[:, 1:2])
    safe_words_s = jnp.where(valid_s[:, :, None], words_s, jnp.uint32(0))
    nope_s = _unpack_fp8_bands_jax(safe_words_s[:, :, :128]).astype(jnp.float32)
    rope_s = _unpack_fp8_bands_jax(safe_words_s[:, :, 128:]).astype(jnp.float32)

    nope_b = nope_s[tok_seq_id]
    rope_b = rope_s[tok_seq_id]
    valid_b = (
        (span_b >= tok_win_bounds[0][:, None])
        & (span_b < tok_win_bounds[1][:, None])
        & (include_window.astype(jnp.bool_)[None, None])
    )

    q_n_f32 = ql_nope.astype(jnp.float32)
    q_r_f32 = q_pe.astype(jnp.float32)

    s_a = (
        jnp.einsum("thd,tkd->thk", q_n_f32, nope_a)
        + jnp.einsum("thd,tkd->thk", q_r_f32, rope_a)
    ) * eff_scale
    s_a = jnp.where(valid_a[:, None, :], s_a, jnp.float32(-jnp.inf))

    s_b = (
        jnp.einsum("thd,tkd->thk", q_n_f32, nope_b)
        + jnp.einsum("thd,tkd->thk", q_r_f32, rope_b)
    ) * eff_scale
    s_b = jnp.where(valid_b[:, None, :], s_b, jnp.float32(-jnp.inf))

    s_all = jnp.concatenate([s_a, s_b], axis=-1)
    v_all = jnp.concatenate([nope_a, nope_b], axis=1)
    m_all = jnp.max(s_all, axis=-1, keepdims=True)
    has_any = ~jnp.isneginf(m_all)
    safe_m = jnp.where(has_any, m_all, jnp.float32(0.0))
    p_all = jnp.where(has_any, jnp.exp(s_all - safe_m), jnp.float32(0.0))
    l_all = jnp.sum(p_all, axis=-1, keepdims=True)
    denom_pos = has_any & (l_all > jnp.float32(0.0))
    safe_l = jnp.where(denom_pos, l_all, jnp.float32(1.0))

    pv = jnp.einsum("thk,tkd->thd", p_all, v_all)
    if k_scale != 1.0:
        pv = pv * k_scale
    out = jnp.where(denom_pos, pv / safe_l, jnp.float32(0.0)).astype(ql_nope.dtype)
    lse = jnp.where(denom_pos, safe_m + jnp.log(safe_l), jnp.float32(-jnp.inf)).squeeze(
        -1
    )
    return out, lse


def _split_window_descriptors_for_dcp_half(
    seq_win_pages: jax.Array,  # i32[max_num_seqs, max_chunks]
    seq_win_rows: jax.Array,  # i32[max_num_seqs, max_chunks]
    seq_win_bounds: jax.Array,  # i32[max_num_seqs, 2]
    tok_win_bounds: jax.Array,  # i32[2, num_tokens]
    is_first_half: jax.Array,  # bool[] or i32[]
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, int]:
    """Partition Bank B's aligned 64-token chunks into two disjoint halves.

    Under DCP=2, rank 0 (`is_first_half=True`) attends chunks `[0, half_chunks)`
    and rank 1 (`is_first_half=False`) attends chunks `[half_chunks, 2*half_chunks)`.
    Both ranks execute identical chunk counts, DMA shapes, and MXU/VPU ops with
    zero `jax.lax.cond`, eliminating DCP1 barrier idle and halving Bank B work.
    """
    max_chunks = seq_win_pages.shape[1]
    half_chunks = _cdiv(max_chunks, 2)
    if max_chunks < 2 * half_chunks:
        pad = 2 * half_chunks - max_chunks
        seq_win_pages = jnp.pad(seq_win_pages, ((0, 0), (0, pad)))
        seq_win_rows = jnp.pad(seq_win_rows, ((0, 0), (0, pad)))

    first = is_first_half.astype(jnp.bool_).reshape(())
    half_tokens = half_chunks * _CHUNK_TOKENS
    pages_h = jnp.where(
        first,
        seq_win_pages[:, :half_chunks],
        seq_win_pages[:, half_chunks : 2 * half_chunks],
    )
    rows_h = jnp.where(
        first,
        seq_win_rows[:, :half_chunks],
        seq_win_rows[:, half_chunks : 2 * half_chunks],
    )
    off_shift = jnp.where(first, jnp.int32(0), jnp.int32(half_tokens))
    seq_bounds_h = jnp.clip(seq_win_bounds - off_shift, jnp.int32(0), half_tokens)
    tok_bounds_h = jnp.clip(tok_win_bounds - off_shift, jnp.int32(0), half_tokens)
    return pages_h, rows_h, seq_bounds_h, tok_bounds_h, half_chunks


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "k_scale",
        "page_size",
        "window_size",
        "attention_kernel_batch_size",
        "use_fast_rows",
        "zero_padding_rows",
        "dcp_window_split",
        "vmem_limit_bytes",
    ),
)
def sparse_dual_bank_decode_attention(
    ql_nope: jax.Array,  # bf16[T, H, 512]
    q_pe: jax.Array,  # bf16[T, H, 64]
    g_nope: jax.Array,  # u32[T, topk, 128]
    g_rope: jax.Array,  # u32[T, topk // rope_pack, 128]
    raw_kv_lens: jax.Array,  # i32[T]
    win_kv_cache: jax.Array,  # u32[num_pages, phys_rows_per_page, 128]
    seq_lens: jax.Array,  # i32[max_num_seqs]
    block_tables: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    query_start_loc: jax.Array,  # i32[max_num_seqs + 1]
    request_distribution: jax.Array,  # i32[3]
    include_window: jax.Array,  # bool[] or i32[]
    *,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    page_size: int = 1024,
    window_size: int = 128,
    attention_kernel_batch_size: int = 8,
    use_fast_rows: bool = False,
    zero_padding_rows: bool = True,
    dcp_window_split: bool = False,
    vmem_limit_bytes: int = _DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[jax.Array, jax.Array]:
    """Single-kernel unified-softmax attention over Bank A (gathered) + Bank B.

    Caller must have already updated ``win_kv_cache`` with this step's new KV
    tokens. Runs the fused TPU Pallas kernel on TPU and the exact pure-JAX
    reference on CPU. When ``dcp_window_split=True`` (DCP=2), ``include_window``
    selects Bank B's first chunk half (True / rank 0) vs second chunk half
    (False / rank 1) so both DCP ranks do symmetric half-size Bank B work.
    """
    num_tokens, num_q_heads, _ = ql_nope.shape
    max_num_seqs = seq_lens.shape[0]
    topk = g_nope.shape[1]
    max_chunks = _max_seq_chunks(window_size, num_tokens)

    (
        seq_win_pages,
        seq_win_rows,
        seq_win_bounds,
        tok_seq_id,
        tok_win_bounds,
        valid_tok,
    ) = prepare_seq_window_descriptors(
        num_tokens,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        num_pages=win_kv_cache.shape[0],
        page_size=page_size,
        window_size=window_size,
    )
    effective_include_window = include_window
    if dcp_window_split:
        (
            seq_win_pages,
            seq_win_rows,
            seq_win_bounds,
            tok_win_bounds,
            max_chunks,
        ) = _split_window_descriptors_for_dcp_half(
            seq_win_pages,
            seq_win_rows,
            seq_win_bounds,
            tok_win_bounds,
            include_window,
        )
        effective_include_window = jnp.asarray(True, dtype=jnp.bool_)
    kv_lens_a = jnp.where(valid_tok, raw_kv_lens.astype(jnp.int32), jnp.int32(0))

    if jax.default_backend() != "tpu":
        return _dual_bank_decode_jax(
            ql_nope,
            q_pe,
            g_nope,
            g_rope,
            kv_lens_a,
            win_kv_cache,
            seq_win_pages,
            seq_win_rows,
            seq_win_bounds,
            tok_seq_id,
            tok_win_bounds,
            effective_include_window,
            sm_scale=sm_scale,
            k_scale=k_scale,
        )

    batch_size = _largest_divisor(num_tokens, attention_kernel_batch_size)
    token_end = jnp.clip(query_start_loc[request_distribution[2]], 0, num_tokens)
    batch_end = ((token_end + batch_size - 1) // batch_size) * batch_size
    grid = (batch_end // batch_size,)

    fast_rows = (
        _align_to(topk // 2 + 1, 128)
        if use_fast_rows and topk >= 2048 and _align_to(topk // 2 + 1, 128) < topk
        else None
    )

    lse_init = jnp.full((num_tokens, num_q_heads), -jnp.inf, dtype=jnp.float32)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [hbm] * 6
    out_specs = [hbm, hbm]

    win_tokens = max_chunks * _CHUNK_TOKENS
    scratch_shapes = [
        pltpu.VMEM((2, batch_size, topk, 128), g_nope.dtype),
        pltpu.VMEM((2, batch_size, g_rope.shape[1], 128), g_rope.dtype),
        pltpu.VMEM((2, max_chunks, _CHUNK_PHYS_ROWS, 128), win_kv_cache.dtype),
        pltpu.VMEM((max_num_seqs, win_tokens, _HEAD_DIM_PADDED), jnp.float8_e4m3fn),
        pltpu.VMEM((2, batch_size, num_q_heads, _NOPE_DIM), ql_nope.dtype),
        pltpu.VMEM((2, batch_size, num_q_heads, _ROPE_DIM), q_pe.dtype),
        pltpu.VMEM((2, batch_size, num_q_heads, _NOPE_DIM), ql_nope.dtype),
        pltpu.VMEM((2, batch_size, num_q_heads), jnp.float32),
        pltpu.SemaphoreType.DMA((6, 2)),
    ]

    inc_i32 = effective_include_window.astype(jnp.int32).reshape(())
    num_seqs_i32 = jnp.clip(request_distribution[2].astype(jnp.int32), 0, max_num_seqs)
    control = jnp.array(
        [
            jnp.int32(0),
            batch_end.astype(jnp.int32),
            inc_i32,
            num_seqs_i32,
        ]
    )
    scalar_prefetches = (
        kv_lens_a,
        seq_win_pages,
        seq_win_rows,
        seq_win_bounds,
        tok_seq_id,
        tok_win_bounds,
        control,
        jnp.zeros((2,), jnp.int32),
    )
    num_prefetch = len(scalar_prefetches)
    kernel_body = functools.partial(
        _dual_bank_attention_kernel,
        sm_scale=sm_scale,
        k_scale=k_scale,
        batch_size=batch_size,
        max_chunks=max_chunks,
        fast_rows=fast_rows,
    )
    scope_name = (
        f"MLA-dualbank-w{window_size}-p_{g_rope.shape[1]}"
        f"-bz_{batch_size}-t_{num_tokens}"
    )
    if fast_rows is not None:
        scope_name += f"-dual{fast_rows}"
    out, lse = jax.named_scope(scope_name)(
        pl.pallas_call(
            kernel_body,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                in_specs=in_specs,
                out_specs=out_specs,
                grid=grid,
                scratch_shapes=scratch_shapes,
            ),
            out_shape=[
                jax.ShapeDtypeStruct(ql_nope.shape, ql_nope.dtype),
                jax.ShapeDtypeStruct(lse_init.shape, lse_init.dtype),
            ],
            input_output_aliases={
                num_prefetch: 0,  # alias output with ql_nope
                num_prefetch + 5: 1,  # alias lse with lse_init
            },
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            name=scope_name,
        )
    )(
        *scalar_prefetches,
        ql_nope,
        q_pe,
        g_nope,
        g_rope,
        win_kv_cache,
        lse_init,
    )
    if zero_padding_rows:
        out = jnp.where(valid_tok[:, None, None], out, jnp.zeros((), dtype=out.dtype))
        lse = jnp.where(valid_tok[:, None], lse, jnp.float32(-jnp.inf))
    return out, lse


def sparse_mla_dual_bank_decode_step(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    g_nope: jax.Array,
    g_rope: jax.Array,
    raw_kv_lens: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    include_window: jax.Array,
    *,
    spec: kv_cache_utils.SparseMLAKVCacheSpec,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    window_size: int = 128,
    attention_kernel_batch_size: int = 8,
    use_fast_rows: bool = False,
    zero_padding_rows: bool = True,
    dcp_window_split: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Write Bank B's new KV rows in place, then run fused Dual-Bank Decode."""
    if jax.default_backend() == "tpu":
        updated_cache = kv_cache_utils.update_sparse_mla_unified_kv_cache(
            kv_cache,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            spec=spec,
        )
    else:
        updated_cache = kv_cache_utils.update_sparse_mla_unified_kv_cache_jax(
            kv_cache,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            spec=spec,
        )
    out, lse = sparse_dual_bank_decode_attention(
        ql_nope,
        q_pe,
        g_nope,
        g_rope,
        raw_kv_lens,
        updated_cache,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        include_window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        page_size=spec.page_size,
        window_size=window_size,
        attention_kernel_batch_size=attention_kernel_batch_size,
        use_fast_rows=use_fast_rows,
        zero_padding_rows=zero_padding_rows,
        dcp_window_split=dcp_window_split,
    )
    return updated_cache, out, lse

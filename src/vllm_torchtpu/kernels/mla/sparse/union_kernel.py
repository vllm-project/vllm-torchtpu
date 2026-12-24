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
"""Token-level 16Q Block Union + 64Q SC Chunk Dedup Sparse MLA Prefill kernel.

Eliminates redundant KV HBM reads and SparseCore indirect gathers during
long-context prefill when nearby queries share overlapping Top-K token indices:

1. **SparseCore direct bitset token-level dedup** (NOT block-128 dedup):
   runs across TPU v7x's 32 SparseCore subcores using windowed direct bitset
   scatter + `plsc.store_compressed` + in-VMEM page-table translation
   (`plsc.load_gather`), deduplicating `chunk_q` queries (64 or 16) in ~0.05–
   0.15 ms (vs ~27 ms for TensorCore `lax.sort`). Emits physical KV row IDs
   in page-coherent logical order along with exact 16-bit per-subgroup
   membership masks, handling multi-sequence ragged chunks, `-1` padding,
   intra-row duplicates, and arbitrary context lengths without silent
   truncation.
2. **Dynamic SparseCore gather** (`dsa_gather_native_sc` with
   `live_row_counts` and `pack_rope_p64=True`): gathers ONLY live unique KV
   rows in dynamic 64-row-masked outer tiles of `U_tile = 6,144` tokens,
   multi-tiled with exact online LSE merge so even `U > 10,240` never
   truncates, spills VMEM, or falls back.
3. **Tiled 16Q Block Union TC attention**: pre-builds split-Q `[chunk_q, H,
   640]` once per chunk in VMEM, streams each `B_kv` tile (512/1024) from HBM
   into VMEM once with double-buffered async DMA, unpacks FP8 KV to BF16 once,
   skips inactive 16Q sub-groups per KV block, and executes native BF16 MXU
   `QK` + `PV` with `exp2` online softmax.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
from vllm_torchtpu.kernels.sparse_core import core_map_helper

UNION_SUBGROUP_Q = 16
UNION_CHUNK_Q = 64
UNION_U_TILE = 6144
UNION_KV_BLOCK = 512
UNION_MEGA_CHUNKS = 8
UNION_INVALID_KEY = 0x7FFFFFFF  # 2**31 - 1
UNION_FAST_SIG_SORT_CAP = 16384
UNION_SC_CAP = 32768
UNION_SC_WINDOW = 32768
UNION_SC_FLUSH = 1024

_LOG2E = float(1.0 / math.log(2.0))
_LN2 = float(math.log(2.0))
_MASK_NEG_SCORE = -1e30
_INIT_MAX_SCORE = -1e20

_SIG_TO_RANK = (
    15,  # 0000: unused / padding
    0,  # 0001: {0}
    6,  # 0010: {1}
    1,  # 0011: {0, 1}
    7,  # 0100: {2}
    11,  # 0101: {0, 2}
    5,  # 0110: {1, 2}
    2,  # 0111: {0, 1, 2}
    9,  # 1000: {3}
    13,  # 1001: {0, 3}
    12,  # 1010: {1, 3}
    14,  # 1011: {0, 1, 3}
    8,  # 1100: {2, 3}
    10,  # 1101: {0, 2, 3}
    4,  # 1110: {1, 2, 3}
    3,  # 1111: {0, 1, 2, 3}
)


class UnionPlan(NamedTuple):
    """Deduplicated physical KV index plan shared across layers with the same top-k."""

    # Physical KV row indices per chunk, with tail padding past `u_lens[c]`
    # hashed to valid physical rows to avoid SparseCore bank hotspots.
    # Shape: i32[num_chunks, u_cap].
    u_phys: jax.Array
    # Per-chunk 16-bit membership masks for each 16Q sub-group (bits 0..15).
    # Shape: u32[num_chunks, num_subgroups, u_cap].
    u_masks: jax.Array
    # Exact number of unique valid KV tokens per chunk. Shape: i32[num_chunks].
    u_lens: jax.Array


def cdiv(a: int | jax.Array, b: int) -> int | jax.Array:
    return (a + b - 1) // b


def _is_tpu_backend() -> bool:
    try:
        return jax.default_backend() == "tpu"
    except Exception:  # noqa: BLE001
        return False


def _has_sparsecore_v7() -> bool:
    if not _is_tpu_backend():
        return False
    info = pltpu.get_tpu_info()
    return (
        info is not None
        and info.sparse_core is not None
        and info.sparse_core.num_lanes == native_sc_gather.NUM_LANES
    )


def _translate_physical_indices(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    page_size: int,
) -> jax.Array:
    """Translates logical top-k indices to physical KV rows; invalid -> INVALID_KEY."""
    num_tokens, _ = topk_indices.shape
    is_live_q = jnp.arange(num_tokens, dtype=jnp.int32) < token_end
    is_valid = (topk_indices >= 0) & is_live_q[:, None]

    if page_indices is not None:
        max_num_seqs = cu_q_lens.shape[0] - 1
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
        pages_per_seq = num_page_indices // max_num_seqs
        tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
        seq_ids_segment = jnp.repeat(
            jnp.arange(max_num_seqs, dtype=jnp.int32),
            tokens_per_seq,
            total_repeat_length=num_tokens,
        )
        safe_topk = jnp.where(is_valid, topk_indices, jnp.int32(0))
        seq_page_ids = safe_topk // page_size
        token_offset = safe_topk % page_size
        if _is_tpu_backend():
            page_ids = sparse_kernel.gather_page_ids(
                page_indices, seq_page_ids, seq_ids_segment, max_num_seqs
            )
        else:
            page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
            windows = page_table[seq_ids_segment]
            page_ids = jnp.take_along_axis(
                windows, jnp.clip(seq_page_ids, 0, pages_per_seq - 1), axis=1
            )
        phys = page_ids * page_size + token_offset
    else:
        phys = topk_indices

    return jnp.where(is_valid, phys, jnp.int32(UNION_INVALID_KEY)).astype(jnp.int32)


def _compact_unique_rows(
    is_emit: jax.Array,  # bool[B, N]
    u_idx: jax.Array,  # i32[B, N]
    keys: jax.Array,  # i32[B, N]
    lo: jax.Array,  # u32[B, N]
    hi: jax.Array | None,  # u32[B, N] or None
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Compacts emitted unique entries to [0, U) without scatter collisions."""
    b, n = keys.shape
    rows = jnp.arange(b, dtype=jnp.int32)[:, None]
    lanes = jnp.arange(n, dtype=jnp.int32)[None, :]
    slots = jnp.where(is_emit, u_idx, n + lanes)

    out_keys = (
        jnp.full((b, 2 * n), UNION_INVALID_KEY, dtype=jnp.int32)
        .at[rows, slots]
        .set(keys, unique_indices=True)[:, :n]
    )
    out_lo = (
        jnp.zeros((b, 2 * n), dtype=jnp.uint32)
        .at[rows, slots]
        .set(lo, unique_indices=True)[:, :n]
    )
    out_hi = None
    if hi is not None:
        out_hi = (
            jnp.zeros((b, 2 * n), dtype=jnp.uint32)
            .at[rows, slots]
            .set(hi, unique_indices=True)[:, :n]
        )
    return out_keys, out_lo, out_hi


def _sort_by_sig_rank(
    u_phys: jax.Array,  # i32[B, N]
    u_lo: jax.Array,  # u32[B, N]
    u_hi: jax.Array,  # u32[B, N]
    u_lens: jax.Array,  # i32[B]
    fast_cap: int = UNION_FAST_SIG_SORT_CAP,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reorders each chunk's unique keys by spatial-locality 4-bit signature."""
    n = u_phys.shape[1]
    rank_lut = jnp.asarray(_SIG_TO_RANK, dtype=jnp.int32)

    def _compute_rank(lo: jax.Array, hi: jax.Array) -> jax.Array:
        m0 = (lo & jnp.uint32(0xFFFF)) != 0
        m1 = (lo >> jnp.uint32(16)) != 0
        m2 = (hi & jnp.uint32(0xFFFF)) != 0
        m3 = (hi >> jnp.uint32(16)) != 0
        sig = (
            m0.astype(jnp.int32)
            | (m1.astype(jnp.int32) << 1)
            | (m2.astype(jnp.int32) << 2)
            | (m3.astype(jnp.int32) << 3)
        )
        return rank_lut[sig]

    def _sort_prefix(cap: int, args):
        phys, lo, hi = args
        r = _compute_rank(lo[:, :cap], hi[:, :cap])
        _, sp, slo, shi = lax.sort(
            (r, phys[:, :cap], lo[:, :cap], hi[:, :cap]),
            dimension=1,
            num_keys=1,
            is_stable=False,
        )
        if cap == n:
            return sp, slo, shi
        return (
            phys.at[:, :cap].set(sp),
            lo.at[:, :cap].set(slo),
            hi.at[:, :cap].set(shi),
        )

    eff_fast_cap = min(fast_cap, n)
    if eff_fast_cap < n:
        return lax.cond(
            jnp.max(u_lens) <= eff_fast_cap,
            functools.partial(_sort_prefix, eff_fast_cap),
            functools.partial(_sort_prefix, n),
            (u_phys, u_lo, u_hi),
        )
    return _sort_prefix(n, (u_phys, u_lo, u_hi))


def _prepare_union_plan_sort(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    page_size: int,
    total_num_pages: int,
    chunk_q: int,
    subgroup_q: int,
    u_cap: int | None = None,
) -> UnionPlan:
    """Exact sort + associative segmented-OR union plan (CPU & overflow fallback)."""
    num_tokens, topk = topk_indices.shape
    num_chunks = num_tokens // chunk_q
    num_subgroups = chunk_q // subgroup_q
    chunk_slots = chunk_q * topk

    phys = _translate_physical_indices(
        topk_indices, page_indices, cu_q_lens, token_end, page_size=page_size
    )
    keys = phys.reshape(num_chunks, chunk_slots)
    q_local = jnp.broadcast_to(
        jnp.arange(chunk_q, dtype=jnp.int32)[None, :, None],
        (num_chunks, chunk_q, topk),
    ).reshape(num_chunks, chunk_slots)

    sorted_keys, sorted_q = lax.sort(
        (keys, q_local), dimension=1, num_keys=1, is_stable=False
    )
    is_valid = sorted_keys != UNION_INVALID_KEY
    is_start = jnp.concatenate(
        [
            jnp.ones((num_chunks, 1), dtype=jnp.bool_),
            sorted_keys[:, 1:] != sorted_keys[:, :-1],
        ],
        axis=1,
    )
    is_last = jnp.concatenate(
        [
            sorted_keys[:, :-1] != sorted_keys[:, 1:],
            jnp.ones((num_chunks, 1), dtype=jnp.bool_),
        ],
        axis=1,
    )
    is_emit = is_last & is_valid

    q_u32 = sorted_q.astype(jnp.uint32)
    if chunk_q <= 32:
        bit_lo = jnp.where(is_valid, jnp.uint32(1) << q_u32, jnp.uint32(0))

        def _seg_or_32(a, b):
            fa, la = a
            fb, lb = b
            return fa | fb, jnp.where(fb, lb, la | lb)

        _, acc_lo = lax.associative_scan(_seg_or_32, (is_start, bit_lo), axis=1)
        acc_hi = None
    else:
        in_lo = is_valid & (sorted_q < 32)
        in_hi = is_valid & (sorted_q >= 32)
        shift_lo = jnp.where(in_lo, q_u32, jnp.uint32(0))
        shift_hi = jnp.where(in_hi, q_u32 - jnp.uint32(32), jnp.uint32(0))
        bit_lo = jnp.where(in_lo, jnp.uint32(1) << shift_lo, jnp.uint32(0))
        bit_hi = jnp.where(in_hi, jnp.uint32(1) << shift_hi, jnp.uint32(0))

        def _seg_or_64(a, b):
            fa, la, ha = a
            fb, lb, hb = b
            return (
                fa | fb,
                jnp.where(fb, lb, la | lb),
                jnp.where(fb, hb, ha | hb),
            )

        _, acc_lo, acc_hi = lax.associative_scan(
            _seg_or_64, (is_start, bit_lo, bit_hi), axis=1
        )

    u_idx = jnp.cumsum(is_emit.astype(jnp.int32), axis=1) - 1
    u_lens = jnp.sum(is_emit.astype(jnp.int32), axis=1).astype(jnp.int32)

    u_phys, u_lo, u_hi = _compact_unique_rows(
        is_emit, u_idx, sorted_keys, acc_lo, acc_hi
    )

    if num_subgroups == 4:
        assert u_hi is not None
        u_phys, u_lo, u_hi = _sort_by_sig_rank(u_phys, u_lo, u_hi, u_lens)

    out_w = chunk_slots if u_cap is None else min(u_cap, chunk_slots)
    u_phys = u_phys[:, :out_w]
    u_lo = u_lo[:, :out_w]
    if u_hi is not None:
        u_hi = u_hi[:, :out_w]

    total_kv_rows = total_num_pages * page_size
    flat_pos = jnp.arange(num_chunks * out_w, dtype=jnp.int32).reshape(
        num_chunks, out_w
    )
    scattered = ((flat_pos * jnp.int32(104729)) & jnp.int32(0x7FFFFFFF)) % jnp.int32(
        total_kv_rows
    )
    valid_slot = jnp.arange(out_w, dtype=jnp.int32)[None, :] < u_lens[:, None]
    u_phys = jnp.where(valid_slot, u_phys, scattered).astype(jnp.int32)

    u_lo = jnp.where(valid_slot, u_lo, jnp.uint32(0))
    masks_list = [u_lo & jnp.uint32(0xFFFF)]
    if num_subgroups >= 2:
        masks_list.append(u_lo >> jnp.uint32(16))
    if num_subgroups >= 4:
        assert u_hi is not None
        u_hi = jnp.where(valid_slot, u_hi, jnp.uint32(0))
        masks_list.append(u_hi & jnp.uint32(0xFFFF))
        masks_list.append(u_hi >> jnp.uint32(16))
    u_masks = jnp.stack(masks_list, axis=1)

    return UnionPlan(u_phys=u_phys, u_masks=u_masks, u_lens=u_lens)


def _sc_bitset_dedup_body(
    topk_hbm_ref,  # i32[num_chunks * chunk_q * topk] (1D flat, 128-aligned)
    page_table_hbm_ref,  # i32[max_num_seqs * padded_pps] (1D flat, 128-aligned)
    seq_ids_hbm_ref,  # i32[num_chunks * 128] (1D flat, 128-aligned)
    row_max_hbm_ref,  # i32[num_chunks * 128] (1D flat, 128-aligned)
    meta_hbm_ref,  # i32[128] = [token_end, ...]
    out_phys_hbm_ref,  # i32[num_chunks * u_cap] (1D flat, 128-aligned)
    out_lo_hbm_ref,  # i32[num_chunks * u_cap] (1D flat, 128-aligned)
    out_hi_hbm_ref,  # i32[num_chunks * u_cap] or i32[128] when chunk_q <= 32
    out_lens_hbm_ref,  # i32[num_chunks * 128] (lane 0 per chunk holds u_len)
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_owners: int,
    num_chunks: int,
    chunk_q: int,
    topk: int,
    u_cap: int,
    window_size: int,
    flush_size: int,
    page_size: int,
    has_page_table: bool,
    padded_pps: int,
    use_hi: bool,
    **scratch: Any,
):
    """SparseCore direct-bitset token dedup + in-VMEM page-table translation.

    Each SparseCore subcore processes `c = owner, owner + 32, ...`:
    - Iterates over contiguous sequence runs inside the chunk (1 run for 95%+
      single-sequence prefill chunks, exact for multi-sequence ragged chunks).
    - For each `window_size`-token window up to the run's max logical index:
      1. Zeroes the bitset table (`mask_lo` [+ `mask_hi` for 64Q]).
      2. Scatters each live query's bit `1 << q` into the bitset table
         (idempotent even for intra-row duplicates).
      3. Compresses non-zero entries via `plsc.store_compressed`, translating
         logical positions to physical KV rows via `plsc.load_gather` on the
         sequence's VMEM-resident page table, flushing to HBM in `flush_size`
         chunks.
    """
    hbm_align = 128
    lanes = native_sc_gather.NUM_LANES  # 16
    lanes_shift = lanes.bit_length() - 1
    win_shift = window_size.bit_length() - 1
    owners_is_po2 = (num_owners & (num_owners - 1)) == 0
    owners_shift = num_owners.bit_length() - 1
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    topk_vecs = topk // lanes
    win_vecs = window_size // lanes
    page_shift = page_size.bit_length() - 1
    page_mask = page_size - 1
    page_is_po2 = (page_size & (page_size - 1)) == 0

    mask_lo = scratch["mask_lo"]  # i32[window_size]
    mask_hi = scratch.get("mask_hi")  # i32[window_size] or None
    topk_buf = scratch["topk_buf"]  # i32[topk]
    pt_buf = scratch["pt_buf"]  # i32[padded_pps]
    seq_buf = scratch["seq_buf"]  # i32[128]
    rmax_buf = scratch["rmax_buf"]  # i32[128]
    meta_buf = scratch["meta_buf"]  # i32[128]
    f_phys = scratch["f_phys"]  # i32[flush_size + 16]
    f_lo = scratch["f_lo"]  # i32[flush_size + 16]
    f_hi = scratch.get("f_hi")  # i32[flush_size + 16] or None
    len_buf = scratch["len_buf"]  # i32[128]
    dma_sem = scratch["dma_sem"]  # DMA((1,))

    cp_meta = pltpu.make_async_copy(meta_hbm_ref, meta_buf, dma_sem.at[0])
    cp_meta.start()
    cp_meta.wait()
    token_end = meta_buf[pl.ds(0, lanes)][0]

    def _copy_in(src, dst):
        cp = pltpu.make_async_copy(src, dst, dma_sem.at[0])
        cp.start()
        cp.wait()

    def _push_out(src, dst):
        cp = pltpu.make_async_copy(src, dst, sem=None, src_sem=dma_sem.at[0])
        cp.start()
        cp.wait()

    def _process_chunk(c):
        chunk_base = c * chunk_q
        live_q = jnp.clip(token_end - chunk_base, 0, chunk_q)
        c_meta_off = pl.multiple_of(c * hbm_align, hbm_align)
        c_out_base = c * u_cap

        _copy_in(seq_ids_hbm_ref.at[pl.ds(c_meta_off, hbm_align)], seq_buf)
        _copy_in(row_max_hbm_ref.at[pl.ds(c_meta_off, hbm_align)], rmax_buf)

        def _flush_block(hbm_off, buf_cnt):
            # Flush `flush_size` entries if room in u_cap, then shift tail down.
            can_write = hbm_off + flush_size <= u_cap

            @pl.when(can_write)
            def _do_write():
                dst_off = pl.multiple_of(c_out_base + hbm_off, hbm_align)
                _push_out(
                    f_phys.at[pl.ds(0, flush_size)],
                    out_phys_hbm_ref.at[pl.ds(dst_off, flush_size)],
                )
                _push_out(
                    f_lo.at[pl.ds(0, flush_size)],
                    out_lo_hbm_ref.at[pl.ds(dst_off, flush_size)],
                )
                if use_hi:
                    assert f_hi is not None
                    _push_out(
                        f_hi.at[pl.ds(0, flush_size)],
                        out_hi_hbm_ref.at[pl.ds(dst_off, flush_size)],
                    )

            # Shift leftover (< 16) elements from [flush_size:] down to [0:16].
            f_phys[pl.ds(0, lanes)] = f_phys[pl.ds(flush_size, lanes)]
            f_lo[pl.ds(0, lanes)] = f_lo[pl.ds(flush_size, lanes)]
            if use_hi:
                assert f_hi is not None
                f_hi[pl.ds(0, lanes)] = f_hi[pl.ds(flush_size, lanes)]
            return hbm_off + flush_size, buf_cnt - flush_size

        def _run_cond(state):
            q_start, _, _, _ = state
            return q_start < live_q

        def _run_seq_segment(state):
            q_start, hbm_off, buf_cnt, total_emitted = state
            cur_seq = plsc.load_gather(
                seq_buf, [jnp.full((lanes,), q_start, jnp.int32)]
            )[0]

            # Find contiguous [q_start, q_end) sharing cur_seq.
            def _find_end_cond(q_i):
                in_b = q_i < live_q
                s_i = plsc.load_gather(
                    seq_buf,
                    [jnp.full((lanes,), jnp.minimum(q_i, chunk_q - 1), jnp.int32)],
                )[0]
                return in_b & (s_i == cur_seq)

            q_end = lax.while_loop(_find_end_cond, lambda q_i: q_i + 1, q_start + 1)

            if has_page_table:
                pt_off = pl.multiple_of(cur_seq * padded_pps, hbm_align)
                _copy_in(page_table_hbm_ref.at[pl.ds(pt_off, padded_pps)], pt_buf)

            # Compute max valid logical position across [q_start, q_end) from
            # precomputed per-row maxima (avoids an extra pass over topk_hbm_ref).
            def _max_q_body(q_i, cur_max):
                rm = plsc.load_gather(rmax_buf, [jnp.full((lanes,), q_i, jnp.int32)])[0]
                return jnp.maximum(cur_max, rm)

            max_pos = lax.fori_loop(q_start, q_end, _max_q_body, jnp.int32(-1))
            num_windows = jnp.where(
                max_pos >= 0,
                lax.shift_right_arithmetic(
                    max_pos + jnp.int32(window_size), jnp.int32(win_shift)
                ),
                jnp.int32(0),
            )

            def _win_body(w_idx, w_state):
                w_hbm_off, w_buf_cnt, w_total = w_state
                w_lo = w_idx * window_size
                w_hi = w_lo + window_size

                # 1. Clear bitset table.
                z_i32 = jnp.zeros((lanes,), jnp.int32)

                def _clear(vi):
                    mask_lo[pl.ds(vi * lanes, lanes)] = z_i32
                    if use_hi:
                        assert mask_hi is not None
                        mask_hi[pl.ds(vi * lanes, lanes)] = z_i32

                plsc.parallel_loop(0, win_vecs, unroll=8)(_clear)

                # 2. Scatter each query's bit into mask_lo / mask_hi.
                def _scatter_q(q_i, _):
                    tk_off = pl.multiple_of((chunk_base + q_i) * topk, hbm_align)
                    _copy_in(topk_hbm_ref.at[pl.ds(tk_off, topk)], topk_buf)
                    if use_hi:
                        is_hi_q = q_i >= 32
                        shift = jnp.where(is_hi_q, q_i - jnp.int32(32), q_i)
                        bit_val = lax.shift_left(jnp.int32(1), shift)
                        bit_vec = jnp.full((lanes,), bit_val, jnp.int32)

                        def _sc_lo(vi):
                            idx = topk_buf[pl.ds(vi * lanes, lanes)]
                            ok = (idx >= w_lo) & (idx < w_hi)
                            off = jnp.where(ok, idx - w_lo, 0)
                            cur = plsc.load_gather(mask_lo, [off], mask=ok)
                            plsc.store_scatter(mask_lo, [off], cur | bit_vec, mask=ok)

                        def _sc_hi(vi):
                            assert mask_hi is not None
                            idx = topk_buf[pl.ds(vi * lanes, lanes)]
                            ok = (idx >= w_lo) & (idx < w_hi)
                            off = jnp.where(ok, idx - w_lo, 0)
                            cur = plsc.load_gather(mask_hi, [off], mask=ok)
                            plsc.store_scatter(mask_hi, [off], cur | bit_vec, mask=ok)

                        pl.when(jnp.logical_not(is_hi_q))(
                            lambda: plsc.parallel_loop(0, topk_vecs, unroll=4)(_sc_lo)
                        )
                        pl.when(is_hi_q)(
                            lambda: plsc.parallel_loop(0, topk_vecs, unroll=4)(_sc_hi)
                        )
                    else:
                        bit_vec = jnp.full(
                            (lanes,), lax.shift_left(jnp.int32(1), q_i), jnp.int32
                        )

                        def _sc_only_lo(vi):
                            idx = topk_buf[pl.ds(vi * lanes, lanes)]
                            ok = (idx >= w_lo) & (idx < w_hi)
                            off = jnp.where(ok, idx - w_lo, 0)
                            cur = plsc.load_gather(mask_lo, [off], mask=ok)
                            plsc.store_scatter(mask_lo, [off], cur | bit_vec, mask=ok)

                        plsc.parallel_loop(0, topk_vecs, unroll=4)(_sc_only_lo)
                    return 0

                lax.fori_loop(q_start, q_end, _scatter_q, 0)

                # 3. Scan bitset window, translate pos -> phys, compress & flush.
                lane_iota = lax.iota(jnp.int32, lanes)

                def _scan_vec(vi, s_state):
                    s_hbm, s_cnt, s_tot = s_state
                    off = vi * lanes
                    ml = mask_lo[pl.ds(off, lanes)]
                    if use_hi:
                        assert mask_hi is not None
                        mh = mask_hi[pl.ds(off, lanes)]
                        active = (ml | mh) != 0
                    else:
                        mh = None
                        active = ml != 0
                    pop = plsc.all_reduce_population_count(active)[0]

                    def _emit():
                        pos = w_lo + off + lane_iota
                        if has_page_table:
                            if page_is_po2:
                                pg = lax.shift_right_arithmetic(
                                    pos, jnp.int32(page_shift)
                                )
                                rem = pos & jnp.int32(page_mask)
                            else:
                                pg = pos // jnp.int32(page_size)
                                rem = pos - pg * jnp.int32(page_size)
                            pg_safe = jnp.clip(pg, 0, padded_pps - 1)
                            phys_pg = plsc.load_gather(pt_buf, [pg_safe], mask=active)
                            phys = phys_pg * jnp.int32(page_size) + rem
                        else:
                            phys = pos
                        plsc.store_compressed(
                            f_phys.at[pl.ds(s_cnt, lanes)], phys, mask=active
                        )
                        plsc.store_compressed(
                            f_lo.at[pl.ds(s_cnt, lanes)], ml, mask=active
                        )
                        if use_hi:
                            assert f_hi is not None and mh is not None
                            plsc.store_compressed(
                                f_hi.at[pl.ds(s_cnt, lanes)], mh, mask=active
                            )

                    pl.when(pop > 0)(_emit)
                    new_cnt = s_cnt + pop
                    new_tot = s_tot + pop
                    new_hbm, new_cnt = lax.cond(
                        new_cnt >= flush_size,
                        lambda pair: _flush_block(pair[0], pair[1]),
                        lambda pair: pair,
                        (s_hbm, new_cnt),
                    )
                    return new_hbm, new_cnt, new_tot

                return lax.fori_loop(
                    0, win_vecs, _scan_vec, (w_hbm_off, w_buf_cnt, w_total)
                )

            hbm_off, buf_cnt, total_emitted = lax.fori_loop(
                0,
                num_windows,
                _win_body,
                (hbm_off, buf_cnt, total_emitted),
            )
            return q_end, hbm_off, buf_cnt, total_emitted

        _, final_hbm_off, final_cnt, total_emitted = lax.while_loop(
            _run_cond,
            _run_seq_segment,
            (jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
        )

        # Flush final tail (< flush_size) padded to a multiple of 16 lanes.
        @pl.when(final_cnt > 0)
        def _flush_tail():
            # Zero the unused part of the final flush_size block so masks are 0.
            pad_vecs = lax.shift_right_arithmetic(
                final_cnt + jnp.int32(lanes - 1), jnp.int32(lanes_shift)
            )
            pad_end = lax.shift_left(pad_vecs, jnp.int32(lanes_shift))
            z_i32 = jnp.zeros((lanes,), jnp.int32)
            # Zero any lanes in [final_cnt, pad_end) and remaining flush block.
            tail_vec = pad_end - jnp.int32(lanes)
            lane_mask = (tail_vec + lax.iota(jnp.int32, lanes)) < final_cnt
            f_lo[pl.ds(tail_vec, lanes)] = jnp.where(
                lane_mask, f_lo[pl.ds(tail_vec, lanes)], z_i32
            )
            if use_hi:
                assert f_hi is not None
                f_hi[pl.ds(tail_vec, lanes)] = jnp.where(
                    lane_mask, f_hi[pl.ds(tail_vec, lanes)], z_i32
                )

            def _zero_rest(vi, _):
                off = vi * lanes
                f_lo[pl.ds(off, lanes)] = z_i32
                if use_hi:
                    assert f_hi is not None
                    f_hi[pl.ds(off, lanes)] = z_i32
                return 0

            lax.fori_loop(pad_vecs, flush_size // lanes, _zero_rest, 0)

            can_write = final_hbm_off + flush_size <= u_cap

            @pl.when(can_write)
            def _write_tail():
                dst_off = pl.multiple_of(c_out_base + final_hbm_off, hbm_align)
                _push_out(
                    f_phys.at[pl.ds(0, flush_size)],
                    out_phys_hbm_ref.at[pl.ds(dst_off, flush_size)],
                )
                _push_out(
                    f_lo.at[pl.ds(0, flush_size)],
                    out_lo_hbm_ref.at[pl.ds(dst_off, flush_size)],
                )
                if use_hi:
                    assert f_hi is not None
                    _push_out(
                        f_hi.at[pl.ds(0, flush_size)],
                        out_hi_hbm_ref.at[pl.ds(dst_off, flush_size)],
                    )

        len_buf[pl.ds(0, lanes)] = jnp.full((lanes,), total_emitted, jnp.int32)
        _push_out(len_buf, out_lens_hbm_ref.at[pl.ds(c_meta_off, hbm_align)])

    # Walk all chunks owned by this subcore: owner, owner + num_owners, ...
    rem_chunks = jnp.int32(num_chunks - 1) - owner
    if owners_is_po2:
        chunks_for_owner = (
            lax.shift_right_arithmetic(rem_chunks, jnp.int32(owners_shift)) + 1
        )
    else:
        chunks_for_owner = rem_chunks // num_owners + 1
    chunks_for_owner = jnp.where(owner < num_chunks, chunks_for_owner, jnp.int32(0))

    def _chunk_loop(i, _):
        _process_chunk(owner + i * num_owners)
        return 0

    lax.fori_loop(0, chunks_for_owner, _chunk_loop, 0)


def _prepare_union_plan_sc(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    page_size: int,
    total_num_pages: int,
    chunk_q: int,
    subgroup_q: int,
) -> UnionPlan:
    """Fast SparseCore direct-bitset token-level dedup with exact overflow fallback."""
    num_tokens, topk = topk_indices.shape
    num_chunks = num_tokens // chunk_q
    num_subgroups = chunk_q // subgroup_q
    chunk_slots = chunk_q * topk
    flush_size = UNION_SC_FLUSH
    # Round u_cap up to a multiple of flush_size (and <= UNION_SC_CAP).
    u_cap = min(UNION_SC_CAP, int(cdiv(chunk_slots, flush_size)) * flush_size)
    use_hi = chunk_q > 32
    lanes = native_sc_gather.NUM_LANES
    hbm_align = 128

    max_num_seqs = cu_q_lens.shape[0] - 1
    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_2d = jnp.repeat(
        jnp.arange(max_num_seqs, dtype=jnp.int32),
        tokens_per_seq,
        total_repeat_length=num_tokens,
    ).reshape(num_chunks, chunk_q)
    seq_ids_flat = jnp.pad(
        seq_ids_2d, ((0, 0), (0, hbm_align - chunk_q)), constant_values=0
    ).reshape(-1)

    has_page_table = page_indices is not None
    if page_indices is not None:
        pages_per_seq = page_indices.shape[0] // max_num_seqs
        padded_pps = max(hbm_align, int(cdiv(pages_per_seq, hbm_align)) * hbm_align)
        page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
        if padded_pps > pages_per_seq:
            page_table = jnp.pad(
                page_table, ((0, 0), (0, padded_pps - pages_per_seq)), constant_values=0
            )
        page_table_flat = page_table.reshape(-1)
    else:
        padded_pps = hbm_align
        page_table_flat = jnp.zeros(
            (max(1, max_num_seqs) * padded_pps,), dtype=jnp.int32
        )

    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    num_cores = sc_info.num_cores if sc_info is not None else native_sc_gather.NUM_CORES
    num_subcores = (
        sc_info.num_subcores if sc_info is not None else native_sc_gather.NUM_SUBCORES
    )
    num_owners = num_cores * num_subcores
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    # 16Q/32Q only needs mask_lo (4 B/pos -> 256 KiB for 65,536 tokens = 1 pass
    # over 60K context); 64Q uses mask_lo + mask_hi (8 B/pos -> 256 KiB for 32K).
    window_size = UNION_SC_WINDOW if use_hi else UNION_SC_WINDOW * 2
    scratch_types: dict[str, Any] = {
        "mask_lo": pltpu.VMEM((window_size,), jnp.int32),
        "topk_buf": pltpu.VMEM((topk,), jnp.int32),
        "pt_buf": pltpu.VMEM((padded_pps,), jnp.int32),
        "seq_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "rmax_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "meta_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "f_phys": pltpu.VMEM((flush_size + lanes,), jnp.int32),
        "f_lo": pltpu.VMEM((flush_size + lanes,), jnp.int32),
        "len_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "dma_sem": pltpu.SemaphoreType.DMA((1,)),
    }
    if use_hi:
        scratch_types["mask_hi"] = pltpu.VMEM((window_size,), jnp.int32)
        scratch_types["f_hi"] = pltpu.VMEM((flush_size + lanes,), jnp.int32)

    meta_vec = jnp.full(
        (hbm_align,), jnp.asarray(token_end, jnp.int32), dtype=jnp.int32
    )
    topk_3d = topk_indices.reshape(num_chunks, chunk_q, topk)
    row_max_2d = jnp.max(topk_3d, axis=-1).astype(jnp.int32)
    row_max_flat = jnp.pad(
        row_max_2d, ((0, 0), (0, hbm_align - chunk_q)), constant_values=-1
    ).reshape(-1)
    topk_flat = topk_indices.reshape(-1)

    body = functools.partial(
        _sc_bitset_dedup_body,
        core_axis_name=mesh.core_axis_name,
        subcore_axis_name=mesh.subcore_axis_name,
        num_owners=num_owners,
        num_chunks=num_chunks,
        chunk_q=chunk_q,
        topk=topk,
        u_cap=u_cap,
        window_size=window_size,
        flush_size=flush_size,
        page_size=page_size,
        has_page_table=has_page_table,
        padded_pps=padded_pps,
        use_hi=use_hi,
    )
    out_phys_flat, out_lo_flat, out_hi_flat, out_lens_flat = core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((num_chunks * u_cap,), jnp.int32),
            jax.ShapeDtypeStruct((num_chunks * u_cap,), jnp.int32),
            jax.ShapeDtypeStruct(
                (num_chunks * u_cap if use_hi else hbm_align,), jnp.int32
            ),
            jax.ShapeDtypeStruct((num_chunks * hbm_align,), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_mla_union_bitset_cq{chunk_q}_w{window_size}_cap{u_cap}",
    )(topk_flat, page_table_flat, seq_ids_flat, row_max_flat, meta_vec)

    out_phys = out_phys_flat.reshape(num_chunks, u_cap)
    out_lo = lax.bitcast_convert_type(out_lo_flat, jnp.uint32).reshape(
        num_chunks, u_cap
    )
    out_hi = lax.bitcast_convert_type(out_hi_flat, jnp.uint32).reshape(
        (num_chunks, u_cap) if use_hi else (1, hbm_align)
    )
    u_lens = out_lens_flat.reshape(num_chunks, hbm_align)[:, 0]

    # Hash tail slots past u_lens[c] across physical cache rows & zero masks.
    total_kv_rows = total_num_pages * page_size
    flat_pos = jnp.arange(num_chunks * u_cap, dtype=jnp.int32).reshape(
        num_chunks, u_cap
    )
    scattered = ((flat_pos * jnp.int32(104729)) & jnp.int32(0x7FFFFFFF)) % jnp.int32(
        total_kv_rows
    )
    valid_slot = jnp.arange(u_cap, dtype=jnp.int32)[None, :] < u_lens[:, None]
    out_phys = jnp.where(valid_slot, out_phys, scattered).astype(jnp.int32)
    out_lo = jnp.where(valid_slot, out_lo, jnp.uint32(0))

    masks_list = [out_lo & jnp.uint32(0xFFFF)]
    if num_subgroups >= 2:
        masks_list.append(out_lo >> jnp.uint32(16))
    if num_subgroups >= 4:
        out_hi = jnp.where(valid_slot, out_hi, jnp.uint32(0))
        masks_list.append(out_hi & jnp.uint32(0xFFFF))
        masks_list.append(out_hi >> jnp.uint32(16))
    u_masks = jnp.stack(masks_list, axis=1)

    sc_plan = UnionPlan(u_phys=out_phys, u_masks=u_masks, u_lens=u_lens)

    # If chunk_slots > u_cap (64Q with adversarial U > 32,768), guard against
    # truncation by falling back to the exact sort path.
    if chunk_slots > u_cap:
        overflow = jnp.max(u_lens) > u_cap
        return lax.cond(
            overflow,
            lambda _: _prepare_union_plan_sort(
                topk_indices,
                page_indices,
                cu_q_lens,
                token_end,
                page_size=page_size,
                total_num_pages=total_num_pages,
                chunk_q=chunk_q,
                subgroup_q=subgroup_q,
                u_cap=u_cap,
            ),
            lambda p: p,
            sc_plan,
        )
    return sc_plan


@functools.partial(
    jax.jit,
    static_argnames=("page_size", "total_num_pages", "chunk_q", "subgroup_q"),
)
def prepare_union_plan(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    page_size: int,
    total_num_pages: int,
    chunk_q: int = UNION_CHUNK_Q,
    subgroup_q: int = UNION_SUBGROUP_Q,
) -> UnionPlan:
    """Computes the token-level deduplicated union plan for all query chunks.

    Uses the fast SparseCore direct-bitset kernel on TPU v7x and the exact
    sort+scan implementation on CPU.
    """
    num_tokens, topk = topk_indices.shape
    if chunk_q % subgroup_q != 0 or subgroup_q != UNION_SUBGROUP_Q:
        raise ValueError(
            f"chunk_q ({chunk_q}) must be a multiple of subgroup_q={UNION_SUBGROUP_Q}"
        )
    if chunk_q not in (16, 32, 64):
        raise ValueError(f"chunk_q must be 16, 32, or 64; got {chunk_q}")
    if num_tokens % chunk_q != 0:
        raise ValueError(
            f"num_tokens ({num_tokens}) must be divisible by chunk_q ({chunk_q})"
        )

    if _has_sparsecore_v7() and topk % 128 == 0:
        return _prepare_union_plan_sc(
            topk_indices,
            page_indices,
            cu_q_lens,
            token_end,
            page_size=page_size,
            total_num_pages=total_num_pages,
            chunk_q=chunk_q,
            subgroup_q=subgroup_q,
        )
    return _prepare_union_plan_sort(
        topk_indices,
        page_indices,
        cu_q_lens,
        token_end,
        page_size=page_size,
        total_num_pages=total_num_pages,
        chunk_q=chunk_q,
        subgroup_q=subgroup_q,
    )


def _select_sc_gather_params(
    out_size: int,
    *,
    ring_slots: int,
) -> tuple[int, int]:
    """Selects valid `(atoms_per_batch, ring_slots)` for `dsa_gather_native_sc`."""
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    num_owners = (
        sc_info.num_cores * sc_info.num_subcores
        if sc_info is not None
        else native_sc_gather.NUM_CORES * native_sc_gather.NUM_SUBCORES
    )
    unit = num_owners * native_sc_gather.OCCURRENCES_PER_ATOM
    if out_size % unit != 0:
        return 1, 0
    max_atoms = out_size // unit
    for cand_atoms, cand_ring in ((8, 4), (4, 2), (2, 0), (1, 0)):
        if max_atoms % cand_atoms == 0:
            eff_ring = min(ring_slots, cand_ring) if ring_slots >= 2 else 0
            if eff_ring >= 2 and cand_atoms <= eff_ring:
                eff_ring = 0
            return cand_atoms, eff_ring
    return 1, 0


def _union_attention_pallas_kernel(
    # Scalar prefetches (SMEM)
    chunk_u_lens_ref,  # i32[mega_chunks]
    tile_active_ref,  # i32[mega_chunks, num_subgroups, max_kv_blocks]
    q_bounds_ref,  # i32[2] = (mega_start_q, token_end)
    # HBM inputs
    q_nope_hbm_ref,  # bf16[total_tokens, num_heads, nope_dim]
    q_pe_hbm_ref,  # bf16[total_tokens, num_heads, rope_dim]
    kv_nope_hbm_ref,  # u32[mega_chunks, u_tile, 128]
    kv_rope_hbm_ref,  # u32[mega_chunks, u_tile // rope_pack, 128]
    mask_hbm_ref,  # u32[mega_chunks, 8, u_tile]
    # HBM outputs
    o_out_hbm_ref,  # bf16[mega_q, num_heads, nope_dim]
    lse_out_hbm_ref,  # f32[mega_q, num_heads]
    # VMEM scratch
    q_nope_vmem_ref,  # bf16[chunk_q, num_heads, nope_dim] (also output staging)
    q_pe_vmem_ref,  # bf16[chunk_q, num_heads, rope_dim]
    q_full_vmem_ref,  # bf16[chunk_q, num_heads, 640] (pre-built once!)
    o_acc_vmem_ref,  # f32[chunk_q, num_heads, nope_dim]
    m_vmem_ref,  # f32[num_subgroups, q_sub_iters, q_sub_rows, 1]
    l_vmem_ref,  # f32[num_subgroups, q_sub_iters, q_sub_rows, 1]
    bkv_nope_x2_ref,  # u32[2, kv_block, 128]
    bkv_rope_x2_ref,  # u32[2, kv_block // rope_pack, 128]
    bmask_x2_ref,  # u32[2, 8, kv_block]
    blse_vmem_ref,  # f32[chunk_q, num_heads]
    sems_ref,  # DMA semaphores [4, 2]
    *,
    sm_scale: float,
    k_scale: float,
    chunk_q: int,
    subgroup_q: int,
    q_sub_tokens: int,
    kv_block: int,
    rope_pack: int,
):
    """Pallas TPU kernel executing 16Q Block Union attention with native BF16 MXU."""
    c = pl.program_id(0)
    mega_start_q = q_bounds_ref[0]
    token_end = q_bounds_ref[1]
    chunk_start_q = mega_start_q + c * chunk_q
    u_len = chunk_u_lens_ref[c]

    num_heads = q_nope_hbm_ref.shape[1]
    nope_dim = q_nope_hbm_ref.shape[2]
    head_dim = 640
    num_subgroups = chunk_q // subgroup_q
    q_sub_iters = subgroup_q // q_sub_tokens
    q_sub_rows = q_sub_tokens * num_heads
    q_dtype = q_nope_hbm_ref.dtype
    scale_log2 = float(sm_scale * k_scale * _LOG2E)
    is_p64 = rope_pack == native_sc_gather.ROPE_PACKING_P64
    kv_rope_block = kv_block // rope_pack

    def _start_fetch_kv(bi, slot):
        k_off = bi * kv_block
        r_off = bi * kv_rope_block
        pltpu.make_async_copy(
            kv_nope_hbm_ref.at[c, pl.ds(k_off, kv_block), :],
            bkv_nope_x2_ref.at[slot],
            sems_ref.at[0, slot],
        ).start()
        pltpu.make_async_copy(
            kv_rope_hbm_ref.at[c, pl.ds(r_off, kv_rope_block), :],
            bkv_rope_x2_ref.at[slot],
            sems_ref.at[1, slot],
        ).start()
        pltpu.make_async_copy(
            mask_hbm_ref.at[c, :, pl.ds(k_off, kv_block)],
            bmask_x2_ref.at[slot],
            sems_ref.at[2, slot],
        ).start()

    def _wait_fetch_kv(slot):
        dst_n = bkv_nope_x2_ref.at[slot]
        pltpu.make_async_copy(dst_n, dst_n, sems_ref.at[0, slot]).wait()
        dst_r = bkv_rope_x2_ref.at[slot]
        pltpu.make_async_copy(dst_r, dst_r, sems_ref.at[1, slot]).wait()
        dst_m = bmask_x2_ref.at[slot]
        pltpu.make_async_copy(dst_m, dst_m, sems_ref.at[2, slot]).wait()

    def _unpack_kv_tile_bf16(slot, bi):
        raw_nope = bkv_nope_x2_ref.at[slot][...]
        kv_nope = pltpu.bitcast(raw_nope, jnp.uint8).reshape(kv_block, nope_dim)
        kv_nope = pltpu.bitcast(kv_nope, jnp.float8_e4m3fn)

        raw_rope = bkv_rope_x2_ref.at[slot][...]
        if is_p64:
            q0 = jnp.pad(raw_rope[:, :64], ((0, 0), (0, 64)))
            q1 = jnp.pad(raw_rope[:, 64:], ((0, 0), (0, 64)))
            raw_rope = jnp.stack([q0, q1], axis=1).reshape(
                kv_block // native_sc_gather.ROPE_PACKING, 128
            )
        kv_rope = pltpu.bitcast(raw_rope, jnp.uint8).reshape(kv_block, 128)
        kv_rope = pltpu.bitcast(kv_rope, jnp.float8_e4m3fn)

        kv = jnp.concatenate([kv_nope, kv_rope], axis=-1)  # fp8[kv_block, 640]
        k_pos = bi * kv_block + lax.broadcasted_iota(jnp.int32, kv.shape, 0)
        kv = jnp.where(k_pos < u_len, kv, 0)
        # Cast FP8 -> BF16 ONCE per KV block so both QK and PV hit native
        # 1-pass BF16 MXU (avoids 6-pass FP32-emulated MXU and repeated casts).
        return kv.astype(jnp.bfloat16)

    def _write_empty_chunk():
        q_nope_vmem_ref[...] = jnp.zeros((chunk_q, num_heads, nope_dim), dtype=q_dtype)
        blse_vmem_ref[...] = jnp.full((chunk_q, num_heads), -jnp.inf, dtype=jnp.float32)
        cp_o = pltpu.make_async_copy(
            q_nope_vmem_ref,
            o_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
            sems_ref.at[3, 0],
        )
        cp_l = pltpu.make_async_copy(
            blse_vmem_ref,
            lse_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :],
            sems_ref.at[3, 1],
        )
        cp_o.start()
        cp_l.start()
        cp_o.wait()
        cp_l.wait()

    def _run_chunk():
        # 1. Fetch chunk queries into VMEM once (zero HBM concat via split-Q).
        cp_qn = pltpu.make_async_copy(
            q_nope_hbm_ref.at[pl.ds(chunk_start_q, chunk_q), :, :],
            q_nope_vmem_ref,
            sems_ref.at[3, 0],
        )
        cp_qp = pltpu.make_async_copy(
            q_pe_hbm_ref.at[pl.ds(chunk_start_q, chunk_q), :, :],
            q_pe_vmem_ref,
            sems_ref.at[3, 1],
        )
        cp_qn.start()
        cp_qp.start()

        # 2. Overlap first KV block DMA and accumulator init with Q DMA.
        num_kv_blocks = cdiv(u_len, kv_block)
        _start_fetch_kv(jnp.int32(0), jnp.int32(0))

        o_acc_vmem_ref[...] = jnp.zeros(
            (chunk_q, num_heads, nope_dim), dtype=jnp.float32
        )
        m_vmem_ref[...] = jnp.full(
            (num_subgroups, q_sub_iters, q_sub_rows, 1),
            _INIT_MAX_SCORE,
            dtype=jnp.float32,
        )
        l_vmem_ref[...] = jnp.zeros(
            (num_subgroups, q_sub_iters, q_sub_rows, 1), dtype=jnp.float32
        )

        cp_qn.wait()
        cp_qp.wait()

        # Pre-build concatenated + padded Q ONCE outside the KV loop!
        for t_blk in range(0, chunk_q, q_sub_tokens):
            qn = q_nope_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :]
            qp = q_pe_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :]
            qf = jnp.concatenate([qn, qp], axis=-1)
            if qf.shape[-1] < head_dim:
                qf = jnp.pad(qf, ((0, 0), (0, 0), (0, head_dim - qf.shape[-1])))
            q_full_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :] = qf.astype(jnp.bfloat16)

        # Compute static 1-hot query bit columns from broadcasted_iota.
        row_iota = lax.broadcasted_iota(jnp.int32, (q_sub_rows, 1), 0)
        if num_heads & (num_heads - 1) == 0:
            head_shift = num_heads.bit_length() - 1
            q_local_in_sub = lax.shift_right_arithmetic(row_iota, jnp.int32(head_shift))
        else:
            q_local_in_sub = row_iota // jnp.int32(num_heads)
        q_bit_cols = [
            jnp.uint32(1)
            << (jnp.int32(qs * q_sub_tokens) + q_local_in_sub).astype(jnp.uint32)
            for qs in range(q_sub_iters)
        ]

        # 3. Main double-buffered KV loop over unique tokens in this outer tile.
        def kv_body(bi, _carry):
            cur = jnp.bitwise_and(bi, 1)
            nxt = 1 - cur

            @pl.when(bi + 1 < num_kv_blocks)
            def _prefetch():
                _start_fetch_kv(bi + 1, nxt)

            _wait_fetch_kv(cur)
            kv_bf16 = _unpack_kv_tile_bf16(cur, bi)  # bf16[kv_block, 640]
            v_bf16 = kv_bf16[:, :nope_dim]  # bf16[kv_block, 512]
            k_in_range = (
                bi * kv_block + lax.broadcasted_iota(jnp.int32, (1, kv_block), 1)
            ) < u_len

            for sg in range(num_subgroups):
                active = tile_active_ref[c, sg, bi] != 0

                @pl.when(active)
                def _attend_sg(sg=sg):
                    mask_sg = bmask_x2_ref[cur, pl.ds(sg, 1), :]  # u32[1, kv_block]

                    prev_p_bf16 = None
                    prev_alpha = None
                    prev_t0 = 0
                    for qs in range(q_sub_iters):
                        t0 = sg * subgroup_q + qs * q_sub_tokens
                        q_sub = q_full_vmem_ref[pl.ds(t0, q_sub_tokens), :, :].reshape(
                            q_sub_rows, head_dim
                        )
                        s = jnp.einsum(
                            "md,nd->mn",
                            q_sub,
                            kv_bf16,
                            preferred_element_type=jnp.float32,
                        )
                        s = s * scale_log2
                        valid = ((mask_sg & q_bit_cols[qs]) != 0) & k_in_range
                        s = jnp.where(valid, s, _MASK_NEG_SCORE)

                        m_prev = m_vmem_ref[sg, qs]
                        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                        p = jnp.exp2(s - m_new)
                        alpha = jnp.exp2(m_prev - m_new)
                        l_new = alpha * l_vmem_ref[sg, qs] + jnp.sum(
                            p, axis=1, keepdims=True
                        )
                        m_vmem_ref[sg, qs] = m_new
                        l_vmem_ref[sg, qs] = l_new
                        p_bf16 = p.astype(jnp.bfloat16)

                        if prev_p_bf16 is not None:
                            assert prev_alpha is not None
                            pv = jnp.einsum(
                                "mn,nd->md",
                                prev_p_bf16,
                                v_bf16,
                                preferred_element_type=jnp.float32,
                            )
                            o_prev = o_acc_vmem_ref[
                                pl.ds(prev_t0, q_sub_tokens), :, :
                            ].reshape(q_sub_rows, nope_dim)
                            o_acc_vmem_ref[pl.ds(prev_t0, q_sub_tokens), :, :] = (
                                prev_alpha * o_prev + pv
                            ).reshape(q_sub_tokens, num_heads, nope_dim)

                        prev_p_bf16 = p_bf16
                        prev_alpha = alpha
                        prev_t0 = t0

                    assert prev_p_bf16 is not None and prev_alpha is not None
                    pv = jnp.einsum(
                        "mn,nd->md",
                        prev_p_bf16,
                        v_bf16,
                        preferred_element_type=jnp.float32,
                    )
                    o_prev = o_acc_vmem_ref[pl.ds(prev_t0, q_sub_tokens), :, :].reshape(
                        q_sub_rows, nope_dim
                    )
                    o_acc_vmem_ref[pl.ds(prev_t0, q_sub_tokens), :, :] = (
                        prev_alpha * o_prev + pv
                    ).reshape(q_sub_tokens, num_heads, nope_dim)

            return 0

        lax.fori_loop(0, num_kv_blocks, kv_body, 0)

        # 4. Finalize O and LSE and stream out to HBM.
        eye_shape = (num_heads, num_heads)
        eye = lax.broadcasted_iota(jnp.int32, eye_shape, 0) == lax.broadcasted_iota(
            jnp.int32, eye_shape, 1
        )
        for sg in range(num_subgroups):
            for qs in range(q_sub_iters):
                t0 = sg * subgroup_q + qs * q_sub_tokens
                m_fin = m_vmem_ref[sg, qs]
                l_fin = l_vmem_ref[sg, qs]
                has_mass = l_fin > 0.0
                l_safe = jnp.where(has_mass, l_fin, 1.0)
                o_raw = o_acc_vmem_ref[pl.ds(t0, q_sub_tokens), :, :].reshape(
                    q_sub_rows, nope_dim
                )
                if k_scale != 1.0:
                    o_raw = o_raw * k_scale
                o_norm = (
                    lax.div(o_raw, l_safe)
                    if q_dtype == jnp.float32
                    else o_raw * pl.reciprocal(l_safe, approx=True)
                )
                o_norm = jnp.where(has_mass, o_norm, 0.0).astype(q_dtype)
                q_nope_vmem_ref[pl.ds(t0, q_sub_tokens), :, :] = o_norm.reshape(
                    q_sub_tokens, num_heads, nope_dim
                )

                lse_col = jnp.where(has_mass, m_fin * _LN2 + jnp.log(l_safe), -jnp.inf)
                for qi in range(q_sub_tokens):
                    col = lse_col[pl.ds(qi * num_heads, num_heads), :]
                    row = jnp.max(
                        jnp.where(eye, jnp.broadcast_to(col, eye_shape), -jnp.inf),
                        axis=0,
                        keepdims=True,
                    )
                    blse_vmem_ref[pl.ds(t0 + qi, 1), :] = row

        cp_o = pltpu.make_async_copy(
            q_nope_vmem_ref,
            o_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
            sems_ref.at[3, 0],
        )
        cp_l = pltpu.make_async_copy(
            blse_vmem_ref,
            lse_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :],
            sems_ref.at[3, 1],
        )
        cp_o.start()
        cp_l.start()
        cp_o.wait()
        cp_l.wait()

    live_chunk = (chunk_start_q < token_end) & (u_len > 0)
    pl.when(live_chunk)(_run_chunk)
    pl.when(jnp.logical_not(live_chunk))(_write_empty_chunk)


def _run_union_tile_tpu(
    q_nope: jax.Array,  # bf16[total_tokens, H, 512]
    q_pe: jax.Array,  # bf16[total_tokens, H, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    tile_phys: jax.Array,  # i32[mega_chunks, u_tile]
    tile_masks: jax.Array,  # u32[mega_chunks, num_subgroups, u_tile]
    tile_u_lens: jax.Array,  # i32[mega_chunks]
    *,
    mega_start_q: int,
    token_end: jax.Array,
    sm_scale: float,
    k_scale: float,
    chunk_q: int,
    subgroup_q: int,
    kv_block: int,
    q_sub_tokens_override: int | None,
    vmem_limit_bytes: int,
    unified: bool,
    sparsecore_gather_ring_slots: int,
    sparsecore_gather_step_rows: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Gathers one `U_tile` slice via SparseCore and attends on TensorCore."""
    mega_chunks, u_tile = tile_phys.shape
    num_subgroups = tile_masks.shape[1]
    _, num_heads, nope_dim = q_nope.shape
    rope_dim = q_pe.shape[-1]
    mega_q = mega_chunks * chunk_q

    use_p64 = unified and u_tile % native_sc_gather.ROPE_PACKING_P64 == 0
    rope_pack = (
        native_sc_gather.ROPE_PACKING_P64 if use_p64 else native_sc_gather.ROPE_PACKING
    )
    out_size = mega_chunks * u_tile
    atoms_per_batch, eff_ring = _select_sc_gather_params(
        out_size, ring_slots=sparsecore_gather_ring_slots
    )
    gathered_nope, gathered_rope = native_sc_gather.dsa_gather_native_sc(
        cache_kv_nope,
        cache_kv_rope,
        tile_phys,
        out_size=out_size,
        atoms_per_batch=atoms_per_batch,
        ring_slots=eff_ring,
        live_row_counts=tile_u_lens.astype(jnp.int32),
        pack_rope_p64=use_p64,
        ring_step_rows=sparsecore_gather_step_rows,
    )
    gathered_nope = gathered_nope.reshape(mega_chunks, u_tile, 128)
    gathered_rope = gathered_rope.reshape(mega_chunks, u_tile // rope_pack, 128)

    max_kv_blocks = u_tile // kv_block
    tile_active = jnp.any(
        tile_masks.reshape(mega_chunks, num_subgroups, max_kv_blocks, kv_block) != 0,
        axis=-1,
    ).astype(jnp.int32)

    if num_subgroups < 8:
        mask_padded = jnp.pad(
            tile_masks, ((0, 0), (0, 8 - num_subgroups), (0, 0)), constant_values=0
        )
    else:
        mask_padded = tile_masks

    if q_sub_tokens_override is not None:
        q_sub_tokens = min(subgroup_q, q_sub_tokens_override)
    else:
        q_sub_tokens = min(subgroup_q, max(1, 256 // num_heads))
    while subgroup_q % q_sub_tokens != 0:
        q_sub_tokens //= 2
    q_sub_iters = subgroup_q // q_sub_tokens
    q_sub_rows = q_sub_tokens * num_heads

    scratch_shapes = [
        pltpu.VMEM((chunk_q, num_heads, nope_dim), q_nope.dtype),  # q_nope + bo
        pltpu.VMEM((chunk_q, num_heads, rope_dim), q_pe.dtype),  # q_pe
        pltpu.VMEM((chunk_q, num_heads, 640), jnp.bfloat16),  # q_full
        pltpu.VMEM((chunk_q, num_heads, nope_dim), jnp.float32),  # o_acc
        pltpu.VMEM((num_subgroups, q_sub_iters, q_sub_rows, 1), jnp.float32),  # m
        pltpu.VMEM((num_subgroups, q_sub_iters, q_sub_rows, 1), jnp.float32),  # l
        pltpu.VMEM((2, kv_block, 128), jnp.uint32),  # bkv_nope_x2
        pltpu.VMEM((2, kv_block // rope_pack, 128), jnp.uint32),  # bkv_rope_x2
        pltpu.VMEM((2, 8, kv_block), jnp.uint32),  # bmask_x2
        pltpu.VMEM((chunk_q, num_heads), jnp.float32),  # blse
        pltpu.SemaphoreType.DMA((4, 2)),  # sems
    ]
    scalar_prefetches = (
        tile_u_lens.astype(jnp.int32),
        tile_active,
        jnp.array([mega_start_q, token_end], dtype=jnp.int32),
    )
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    out_specs = [
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    scope_name = (
        f"MLA-union-cq{chunk_q}_sq{subgroup_q}_ut{u_tile}_"
        f"kb{kv_block}_qs{q_sub_tokens}_mc{mega_chunks}"
    )
    body = functools.partial(
        _union_attention_pallas_kernel,
        sm_scale=sm_scale,
        k_scale=k_scale,
        chunk_q=chunk_q,
        subgroup_q=subgroup_q,
        q_sub_tokens=q_sub_tokens,
        kv_block=kv_block,
        rope_pack=rope_pack,
    )
    kernel = jax.named_scope(scope_name)(
        pl.pallas_call(
            body,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(mega_chunks,),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((mega_q, num_heads, nope_dim), q_nope.dtype),
                jax.ShapeDtypeStruct((mega_q, num_heads), jnp.float32),
            ],
            name=scope_name,
        )
    )
    o_out, lse_out = kernel(
        *scalar_prefetches,
        q_nope,
        q_pe,
        gathered_nope,
        gathered_rope,
        mask_padded,
    )
    return o_out, lse_out


def _unpack_sc_cache_host_jax(
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    phys_rows: jax.Array,  # i32[..., U]
    *,
    unified: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX unpack of native-SC uint32 caches for CPU reference/tests."""
    if unified:
        flat = cache_kv_nope.reshape(-1, native_sc_gather.UNIFIED_TOKEN_WORDS)
        gathered = flat[phys_rows]
        nope_u32 = gathered[..., :128]
        rope_u32 = gathered[..., 128:]
        nope_u8 = jax.lax.bitcast_convert_type(nope_u32, jnp.uint8)
        nope_fp8 = jax.lax.bitcast_convert_type(
            jnp.swapaxes(nope_u8, -2, -1).reshape(*phys_rows.shape, 512),
            jnp.float8_e4m3fn,
        )
        rope_u8 = jax.lax.bitcast_convert_type(rope_u32, jnp.uint8)
        rope_fp8 = jax.lax.bitcast_convert_type(
            jnp.swapaxes(rope_u8, -2, -1).reshape(*phys_rows.shape, 64),
            jnp.float8_e4m3fn,
        )
        return nope_fp8, rope_fp8

    assert cache_kv_rope is not None
    nope_flat = cache_kv_nope.reshape(-1, 128)
    total_tokens = nope_flat.shape[0]
    rope_words = cache_kv_rope.size // total_tokens
    rope_flat = cache_kv_rope.reshape(-1, rope_words)

    nope_u32 = nope_flat[phys_rows]
    nope_u8 = jax.lax.bitcast_convert_type(nope_u32, jnp.uint8)
    nope_fp8 = jax.lax.bitcast_convert_type(
        jnp.swapaxes(nope_u8, -2, -1).reshape(*phys_rows.shape, 512),
        jnp.float8_e4m3fn,
    )
    rope_u32 = rope_flat[phys_rows]
    rope_u8 = jax.lax.bitcast_convert_type(rope_u32, jnp.uint8)
    rope_full = jnp.swapaxes(rope_u8, -2, -1).reshape(*phys_rows.shape, rope_words * 4)
    rope_fp8 = jax.lax.bitcast_convert_type(rope_full[..., :64], jnp.float8_e4m3fn)
    return nope_fp8, rope_fp8


def _run_union_tile_reference(
    q_nope: jax.Array,  # [total_tokens, H, 512]
    q_pe: jax.Array,  # [total_tokens, H, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    tile_phys: jax.Array,  # i32[mega_chunks, u_tile]
    tile_masks: jax.Array,  # u32[mega_chunks, num_subgroups, u_tile]
    tile_u_lens: jax.Array,  # i32[mega_chunks]
    *,
    mega_start_q: int,
    token_end: jax.Array,
    sm_scale: float,
    k_scale: float,
    chunk_q: int,
    subgroup_q: int,
    kv_block: int,
    unified: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX reference mirroring `_union_attention_pallas_kernel` on CPU."""
    del kv_block
    mega_chunks, u_tile = tile_phys.shape
    num_subgroups = tile_masks.shape[1]
    _, num_heads, nope_dim = q_nope.shape
    mega_q = mega_chunks * chunk_q
    q_dtype = q_nope.dtype

    kv_nope, kv_rope = _unpack_sc_cache_host_jax(
        cache_kv_nope, cache_kv_rope, tile_phys, unified=unified
    )
    k_in_range = jnp.arange(u_tile, dtype=jnp.int32)[None, :] < tile_u_lens[:, None]
    kv_nope_f32 = jnp.where(k_in_range[:, :, None], kv_nope.astype(jnp.float32), 0.0)
    kv_rope_f32 = jnp.where(k_in_range[:, :, None], kv_rope.astype(jnp.float32), 0.0)

    qn_slice = jax.lax.dynamic_slice_in_dim(q_nope, mega_start_q, mega_q, axis=0)
    qp_slice = jax.lax.dynamic_slice_in_dim(q_pe, mega_start_q, mega_q, axis=0)
    qn_c = qn_slice.reshape(mega_chunks, num_subgroups, subgroup_q, num_heads, nope_dim)
    qp_c = qp_slice.reshape(mega_chunks, num_subgroups, subgroup_q, num_heads, 64)

    scale_log2 = float(sm_scale * k_scale * _LOG2E)
    q_bits = (jnp.uint32(1) << jnp.arange(subgroup_q, dtype=jnp.uint32))[
        None, None, :, None
    ]
    valid = ((tile_masks[:, :, None, :] & q_bits) != 0) & k_in_range[:, None, None, :]

    scores = (
        jnp.einsum("csqhd,ckd->csqhk", qn_c.astype(jnp.float32), kv_nope_f32)
        + jnp.einsum("csqhd,ckd->csqhk", qp_c.astype(jnp.float32), kv_rope_f32)
    ) * scale_log2
    scores = jnp.where(valid[:, :, :, None, :], scores, _MASK_NEG_SCORE)

    m = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), _INIT_MAX_SCORE)
    p = jnp.exp2(scores - m)
    l_sum = jnp.sum(p, axis=-1, keepdims=True)
    has_mass = l_sum > 0.0
    l_safe = jnp.where(has_mass, l_sum, 1.0)
    pv = jnp.einsum("csqhk,ckd->csqhd", p, kv_nope_f32)
    if k_scale != 1.0:
        pv = pv * k_scale
    out = jnp.where(has_mass, pv / l_safe, 0.0).astype(q_dtype)
    lse = jnp.where(
        has_mass[..., 0], m[..., 0] * _LN2 + jnp.log(l_safe[..., 0]), -jnp.inf
    )

    q_live = (mega_start_q + jnp.arange(mega_q, dtype=jnp.int32)) < token_end
    out = jnp.where(q_live[:, None, None], out.reshape(mega_q, num_heads, nope_dim), 0)
    lse = jnp.where(q_live[:, None], lse.reshape(mega_q, num_heads), -jnp.inf)
    return out, lse


def _merge_tile_lse(
    out_a: jax.Array,  # bf16[M_q, H, D]
    lse_a: jax.Array,  # f32[M_q, H]
    out_b: jax.Array,  # bf16[M_q, H, D]
    lse_b: jax.Array,  # f32[M_q, H]
) -> tuple[jax.Array, jax.Array]:
    """Exact 2-way online LSE merge handling `-inf` empty tiles cleanly."""
    m = jnp.maximum(lse_a, lse_b)
    both_empty = jnp.isneginf(m)
    m_safe = jnp.where(both_empty, 0.0, m)
    wa = jnp.where(jnp.isneginf(lse_a), 0.0, jnp.exp(lse_a - m_safe))
    wb = jnp.where(jnp.isneginf(lse_b), 0.0, jnp.exp(lse_b - m_safe))
    denom = wa + wb
    denom_safe = jnp.where(denom > 0.0, denom, 1.0)
    merged_out = (
        (
            wa[:, :, None] * out_a.astype(jnp.float32)
            + wb[:, :, None] * out_b.astype(jnp.float32)
        )
        / denom_safe[:, :, None]
    ).astype(out_a.dtype)
    merged_out = jnp.where(both_empty[:, :, None], 0, merged_out)
    merged_lse = jnp.where(both_empty, -jnp.inf, m_safe + jnp.log(denom_safe))
    return merged_out, merged_lse


def supports_union_prefill(
    q_nope: jax.Array,
    q_pe: jax.Array,
    topk_indices: jax.Array,
    *,
    cache_layout: str,
    window_size: int | None,
    min_tokens: int = 128,
    chunk_q: int = UNION_CHUNK_Q,
) -> bool:
    """Whether the token-level 16Q/64Q union prefill path applies cleanly."""
    if window_size is not None:
        return False
    if cache_layout not in (
        sparse_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        sparse_kernel.SPARSECORE_CACHE_LAYOUT,
    ):
        return False
    if q_nope.ndim != 3 or q_pe.ndim != 3 or topk_indices.ndim != 2:
        return False
    num_tokens, num_heads, nope_dim = q_nope.shape
    if num_tokens < min_tokens or num_tokens % chunk_q != 0:
        return False
    if topk_indices.shape[0] != num_tokens or topk_indices.shape[1] < 512:
        return False
    if nope_dim != 512 or q_pe.shape[-1] != 64:
        return False
    if (
        num_heads <= 0
        or num_heads % 2 != 0
        or (256 % num_heads != 0 and num_heads % 16 != 0)
    ):
        return False
    return sparse_kernel.supports_split_q(q_nope, q_pe)


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "k_scale",
        "return_lse",
        "cache_layout",
        "chunk_q",
        "subgroup_q",
        "u_tile",
        "kv_block",
        "q_sub_tokens",
        "mega_chunks",
        "vmem_limit_bytes",
        "sparsecore_gather_ring_slots",
        "sparsecore_gather_step_rows",
        "use_pallas",
    ),
)
def sparse_mla_union_prefill(
    q_nope: jax.Array,  # bf16[num_tokens, num_heads, 512]
    q_pe: jax.Array,  # bf16[num_tokens, num_heads, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    union_plan: UnionPlan | None = None,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    cache_layout: str = sparse_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
    chunk_q: int = UNION_CHUNK_Q,
    subgroup_q: int = UNION_SUBGROUP_Q,
    u_tile: int = UNION_U_TILE,
    kv_block: int = UNION_KV_BLOCK,
    q_sub_tokens: int | None = None,
    mega_chunks: int = UNION_MEGA_CHUNKS,
    vmem_limit_bytes: int = sparse_kernel.DEFAULT_VMEM_LIMIT_BYTES,
    sparsecore_gather_ring_slots: int = (
        sparse_kernel.DEFAULT_SPARSECORE_GATHER_RING_SLOTS
    ),
    sparsecore_gather_step_rows: int | None = None,
    use_pallas: bool | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Token-level 16Q Block Union + 64Q SC Chunk Dedup Sparse MLA Prefill."""
    unified = cache_layout == sparse_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    page_size = cache_kv_nope.shape[1] * 8 // 9 if unified else cache_kv_nope.shape[1]
    total_num_pages = cache_kv_nope.shape[0]
    token_end = cu_q_lens[distribution[2]]

    if u_tile % kv_block != 0 or u_tile % native_sc_gather.OCCURRENCES_PER_ATOM != 0:
        raise ValueError(
            f"u_tile ({u_tile}) must be divisible by kv_block ({kv_block}) and "
            f"{native_sc_gather.OCCURRENCES_PER_ATOM}"
        )

    plan = (
        union_plan
        if union_plan is not None
        else prepare_union_plan(
            topk_indices,
            page_indices,
            cu_q_lens,
            token_end,
            page_size=page_size,
            total_num_pages=total_num_pages,
            chunk_q=chunk_q,
            subgroup_q=subgroup_q,
        )
    )

    u_phys, u_masks, u_lens = plan
    num_chunks, u_cap = u_phys.shape

    padded_u_cap = int(cdiv(u_cap, u_tile)) * u_tile
    if padded_u_cap > u_cap:
        pad_w = padded_u_cap - u_cap
        u_phys = jnp.pad(u_phys, ((0, 0), (0, pad_w)), constant_values=0)
        u_masks = jnp.pad(u_masks, ((0, 0), (0, 0), (0, pad_w)), constant_values=0)

    eff_mega = min(mega_chunks, num_chunks)
    while num_chunks % eff_mega != 0:
        eff_mega //= 2
    num_megas = num_chunks // eff_mega
    run_pallas = _is_tpu_backend() if use_pallas is None else use_pallas

    def _run_tile(
        mega_idx: int,
        tile_idx: jax.Array,
        m_phys: jax.Array,
        m_masks: jax.Array,
        m_lens: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        start_u = tile_idx * jnp.int32(u_tile)
        t_phys = lax.dynamic_slice_in_dim(m_phys, start_u, u_tile, axis=1)
        t_masks = lax.dynamic_slice_in_dim(m_masks, start_u, u_tile, axis=2)
        t_lens = jnp.clip(m_lens - start_u, 0, u_tile).astype(jnp.int32)
        mega_start_q = mega_idx * eff_mega * chunk_q
        if run_pallas:
            return _run_union_tile_tpu(
                q_nope,
                q_pe,
                cache_kv_nope,
                cache_kv_rope,
                t_phys,
                t_masks,
                t_lens,
                mega_start_q=mega_start_q,
                token_end=token_end,
                sm_scale=sm_scale,
                k_scale=k_scale,
                chunk_q=chunk_q,
                subgroup_q=subgroup_q,
                kv_block=kv_block,
                q_sub_tokens_override=q_sub_tokens,
                vmem_limit_bytes=vmem_limit_bytes,
                unified=unified,
                sparsecore_gather_ring_slots=sparsecore_gather_ring_slots,
                sparsecore_gather_step_rows=sparsecore_gather_step_rows,
            )
        return _run_union_tile_reference(
            q_nope,
            q_pe,
            cache_kv_nope,
            cache_kv_rope,
            t_phys,
            t_masks,
            t_lens,
            mega_start_q=mega_start_q,
            token_end=token_end,
            sm_scale=sm_scale,
            k_scale=k_scale,
            chunk_q=chunk_q,
            subgroup_q=subgroup_q,
            kv_block=kv_block,
            unified=unified,
        )

    out_parts: list[jax.Array] = []
    lse_parts: list[jax.Array] = []
    for m_idx in range(num_megas):
        c0 = m_idx * eff_mega
        c1 = c0 + eff_mega
        m_phys = u_phys[c0:c1]
        m_masks = u_masks[c0:c1]
        m_lens = u_lens[c0:c1]

        out_acc, lse_acc = _run_tile(m_idx, jnp.int32(0), m_phys, m_masks, m_lens)

        max_u = jnp.max(m_lens)
        num_outer = jnp.asarray(cdiv(max_u, u_tile), dtype=jnp.int32)

        def _overflow_pass(
            carry,
            *,
            _m_idx=m_idx,
            _m_phys=m_phys,
            _m_masks=m_masks,
            _m_lens=m_lens,
            _num_outer=num_outer,
        ):
            def _tile_step(t_idx, state):
                cur_o, cur_lse = state
                t_o, t_lse = _run_tile(_m_idx, t_idx, _m_phys, _m_masks, _m_lens)
                return _merge_tile_lse(cur_o, cur_lse, t_o, t_lse)

            return lax.fori_loop(jnp.int32(1), _num_outer, _tile_step, carry)

        out_acc, lse_acc = lax.cond(
            max_u > u_tile,
            _overflow_pass,
            lambda carry: carry,
            (out_acc, lse_acc),
        )
        out_parts.append(out_acc)
        lse_parts.append(lse_acc)

    out = jnp.concatenate(out_parts, axis=0) if len(out_parts) > 1 else out_parts[0]
    if return_lse:
        lse = jnp.concatenate(lse_parts, axis=0) if len(lse_parts) > 1 else lse_parts[0]
        return cast(jax.Array, out), cast(jax.Array, lse)
    return cast(jax.Array, out)

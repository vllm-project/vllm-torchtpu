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
"""Token-level 16Q Block Union + 32Q/64Q SC Chunk Dedup Sparse MLA Prefill kernel.

Eliminates redundant KV HBM reads and SparseCore indirect gathers during
long-context prefill when nearby queries share overlapping Top-K token indices:

1. **SparseCore direct-bitset token-level dedup with 3-bucket subgroup
   partitioning** (NOT block-128 dedup):
   runs across TPU v7x's 32 SparseCore subcores (`chunk_q=32` gives 100% 32/32
   subcore occupancy for `T=1024` with a single 65,536-token VMEM bitset
   window), double-buffering `topk_indices` HBM reads, translating logical
   indices to physical KV rows via in-VMEM `plsc.load_gather` on the page
   table, and emitting `[sg0_only | both | sg1_only]` with exact per-subgroup
   bounds `(sg_starts, sg_ends)` and zero post-SC TensorCore compaction pass.
2. **Trace-scoped shared-indexer plan reuse**:
   when consecutive layers share identical `(topk_indices, page_indices,
   cu_q_lens, distribution)` inside the same compiled trace (GLM-5.4's
   `[full, shared, shared, shared]` cadence and PP=1 Cycle 0 -> Cycle 1),
   `prepare_union_plan` reuses the exact SSA `UnionPlan` outputs so
   `sc_mla_union_bitset` executes once per full-indexer anchor.
3. **Dynamic SparseCore gather** (`dsa_gather_native_sc` with
   `live_row_counts` and `pack_rope_p64=True`): gathers ONLY live unique KV
   rows in dynamic outer tiles of `U_tile = 6,144` tokens, multi-tiled with
   exact 2-way online LSE merge so even `U > 10,240` never truncates, spills
   VMEM, or falls back.
4. **Tiled 16Q Block Union TC attention**:
   - Zero `input_output_aliases` on `q_nope_hbm_ref` (stacks cleanly with
     Cycle-1 Bank B split-Q fusion without `copy.q_hbm_ref`).
   - Pre-scales split-Q once per chunk, skips inactive 16Q subgroups via
     SC-emitted `(sg_starts, sg_ends)`, eliminates prologue `o_acc`/`m`/`l`
     zero-fills, computes 1-bit validity masks at per-token granularity (64x
     fewer bit-ops), and uses 128-lane `lane_sum` accumulators instead of
     in-loop cross-lane reductions.
"""

from __future__ import annotations

import functools
import math
import weakref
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
UNION_CHUNK_Q = 32
UNION_U_TILE = 6144
UNION_KV_BLOCK = 1024
UNION_MEGA_CHUNKS = 32
UNION_INVALID_KEY = 0x7FFFFFFF  # 2**31 - 1
UNION_SC_CAP_32 = 16384
UNION_SC_CAP_64 = 32768
UNION_SC_WINDOW = 32768
UNION_SC_FLUSH = 1024

_LOG2E = float(1.0 / math.log(2.0))
_LN2 = float(math.log(2.0))
_MASK_NEG_SCORE = -1e30
_INIT_MAX_SCORE = -1e20
_FP8_P_LOG2_SHIFT = 8.0  # exp2(s - (m - 8)) == 256 * exp2(s - m), zero VPU mul!
_FP8_Q_MAX = 240.0


class UnionPlan(NamedTuple):
    """Deduplicated physical KV index plan shared across layers with the same top-k."""

    # Physical KV row indices per chunk. Shape: i32[num_chunks, u_cap].
    u_phys: jax.Array
    # Per-chunk packed 32-bit query membership words.
    # Shape: u32[num_chunks, mask_words, u_cap] where mask_words = 1 for
    # chunk_q in (16, 32) and mask_words = 2 for chunk_q == 64.
    u_masks: jax.Array
    # Exact number of unique valid KV tokens per chunk. Shape: i32[num_chunks].
    u_lens: jax.Array
    # Inclusive/exclusive active token ranges per 16Q subgroup in [0, u_cap].
    # Shape: i32[num_chunks, num_subgroups].
    sg_starts: jax.Array
    sg_ends: jax.Array


# Trace-scoped SSA memoization for `prepare_union_plan` so shared-indexer
# layers (`[full, shared, shared, shared]` + PP=1 Cycle 1) reuse one
# `sc_mla_union_bitset` execution inside the same compiled HLO graph.
_TRACE_PLAN_CACHE: dict[int, list[tuple[Any, ...]]] = {}


def _lookup_trace_plan(
    trace_obj: Any,
    topk_indices: jax.Array,
    page_indices: jax.Array | None,
    cu_q_lens: jax.Array,
    end_key: jax.Array,
    cfg: tuple[int, int, int, int, bool, int],
) -> UnionPlan | None:
    tid = id(trace_obj)
    entries = _TRACE_PLAN_CACHE.get(tid)
    if not entries:
        return None
    for entry in entries:
        t_ref, e_tk, e_pg, e_cu, e_ek, e_cfg, plan = entry
        if (
            t_ref() is trace_obj
            and e_cfg == cfg
            and e_tk is topk_indices
            and e_pg is page_indices
            and e_cu is cu_q_lens
            and e_ek is end_key
        ):
            return plan
    return None


def _store_trace_plan(
    trace_obj: Any,
    topk_indices: jax.Array,
    page_indices: jax.Array | None,
    cu_q_lens: jax.Array,
    end_key: jax.Array,
    cfg: tuple[int, int, int, int, bool, int],
    plan: UnionPlan,
) -> None:
    try:
        t_ref = weakref.ref(trace_obj)
    except TypeError:
        return
    tid = id(trace_obj)
    # Prune dead traces so we never retain tracers across compilations.
    dead = [k for k, v in _TRACE_PLAN_CACHE.items() if not v or v[0][0]() is None]
    for k in dead:
        _TRACE_PLAN_CACHE.pop(k, None)
    entries = _TRACE_PLAN_CACHE.setdefault(tid, [])
    entries.append((t_ref, topk_indices, page_indices, cu_q_lens, end_key, cfg, plan))
    if len(entries) > 16:
        del entries[:-16]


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
    del total_num_pages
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

    out_w = chunk_slots if u_cap is None else min(u_cap, chunk_slots)
    u_phys = u_phys[:, :out_w]
    u_lo = u_lo[:, :out_w]
    if u_hi is not None:
        u_hi = u_hi[:, :out_w]

    valid_slot = jnp.arange(out_w, dtype=jnp.int32)[None, :] < u_lens[:, None]
    u_phys = jnp.where(valid_slot, u_phys, jnp.int32(0)).astype(jnp.int32)
    u_lo = jnp.where(valid_slot, u_lo, jnp.uint32(0))

    if chunk_q <= 32:
        u_masks = u_lo[:, None, :]
    else:
        assert u_hi is not None
        u_hi = jnp.where(valid_slot, u_hi, jnp.uint32(0))
        u_masks = jnp.stack([u_lo, u_hi], axis=1)

    # Sort fallback covers full [0, u_len) for every subgroup (exact bounds).
    sg_starts = jnp.zeros((num_chunks, num_subgroups), dtype=jnp.int32)
    sg_ends = jnp.broadcast_to(u_lens[:, None], (num_chunks, num_subgroups))

    return UnionPlan(
        u_phys=u_phys,
        u_masks=u_masks,
        u_lens=u_lens,
        sg_starts=sg_starts,
        sg_ends=sg_ends,
    )


def _sc_bitset_dedup_body(
    topk_hbm_ref,  # i32[num_chunks * chunk_q * topk] (1D flat, 128-aligned)
    page_table_hbm_ref,  # i32[max_num_seqs * padded_pps] (1D flat, 128-aligned)
    seq_ids_hbm_ref,  # i32[num_chunks * 128] (1D flat, 128-aligned)
    row_max_hbm_ref,  # i32[num_chunks * 128] (1D flat, 128-aligned)
    meta_hbm_ref,  # i32[128] = [token_end, ...]
    out_phys_hbm_ref,  # i32[num_chunks * u_cap] (1D flat, 128-aligned)
    out_lo_hbm_ref,  # i32[num_chunks * u_cap] (1D flat, 128-aligned)
    out_hi_hbm_ref,  # i32[num_chunks * u_cap] or i32[128] when chunk_q <= 32
    out_meta_hbm_ref,  # i32[num_chunks * 128]: [u_len, sg0_s, sg0_e, sg1_s, sg1_e, ...]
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
    max_valid_pos: int,
    min_tokens: int,
    use_hi: bool,
    **scratch: Any,
):
    """SparseCore direct-bitset token dedup + 3-bucket subgroup partition.

    Runs across TPU v7x's 32 SparseCore subcores (`chunk_q=32` -> 1 chunk per
    subcore for `T=1024`, 100% occupancy):
    - Double-buffers `topk_buf[2, topk]` HBM DMA with scatter compute.
    - For `chunk_q=32` (2 subgroups) and `chunk_q=64` (2 halves = 4 subgroups),
      emits tokens in 3 contiguous buckets `[left_only | both | right_only]`
      and records exact `(left_start, left_end, right_start, right_end)` in
      `out_meta_hbm_ref`, enabling zero-cost subgroup KV-block skipping in the
      TensorCore kernel without any TC sort or post-SC HBM pass.
    """
    hbm_align = 128
    lanes = native_sc_gather.NUM_LANES  # 16
    lanes_shift = lanes.bit_length() - 1
    win_shift = window_size.bit_length() - 1
    owners_is_po2 = (num_owners & (num_owners - 1)) == 0
    owners_shift = num_owners.bit_length() - 1
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    topk_vecs = topk // lanes
    page_shift = page_size.bit_length() - 1
    page_mask = page_size - 1
    page_is_po2 = (page_size & (page_size - 1)) == 0
    use_3bucket = chunk_q >= 32

    mask_lo = scratch["mask_lo"]  # i32[window_size]
    mask_hi = scratch.get("mask_hi")  # i32[window_size] or None
    topk_buf = scratch["topk_buf"]  # i32[2 * topk] (1D flat double-buffered)
    pt_buf = scratch["pt_buf"]  # i32[padded_pps]
    seq_buf = scratch["seq_buf"]  # i32[128]
    rmax_buf = scratch["rmax_buf"]  # i32[128]
    meta_buf = scratch["meta_buf"]  # i32[128]
    f_phys = scratch["f_phys"]  # i32[flush_size + 16]
    f_lo = scratch["f_lo"]  # i32[flush_size + 16]
    f_hi = scratch.get("f_hi")  # i32[flush_size + 16] or None
    len_buf = scratch["len_buf"]  # i32[128]
    dma_sem = scratch["dma_sem"]  # DMA((2,))

    cp_meta = pltpu.make_async_copy(meta_hbm_ref, meta_buf, dma_sem.at[0])
    cp_meta.start()
    cp_meta.wait()
    token_end = meta_buf[pl.ds(0, lanes)][0]

    def _copy_in(src, dst, sem_idx=0):
        cp = pltpu.make_async_copy(src, dst, dma_sem.at[sem_idx])
        cp.start()
        cp.wait()

    def _push_out(src, dst):
        cp = pltpu.make_async_copy(src, dst, sem=None, src_sem=dma_sem.at[0])
        cp.start()
        cp.wait()

    def _process_chunk(c):
        chunk_base = c * chunk_q
        eff_token_end = jnp.where(
            token_end >= jnp.int32(min_tokens), token_end, jnp.int32(0)
        )
        live_q = jnp.clip(eff_token_end - chunk_base, 0, chunk_q)
        c_meta_off = pl.multiple_of(c * hbm_align, hbm_align)
        c_out_base = c * u_cap

        _copy_in(seq_ids_hbm_ref.at[pl.ds(c_meta_off, hbm_align)], seq_buf)
        _copy_in(row_max_hbm_ref.at[pl.ds(c_meta_off, hbm_align)], rmax_buf)

        def _flush_block(hbm_off, buf_cnt):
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

            f_phys[pl.ds(0, lanes)] = f_phys[pl.ds(flush_size, lanes)]
            f_lo[pl.ds(0, lanes)] = f_lo[pl.ds(flush_size, lanes)]
            if use_hi:
                assert f_hi is not None
                f_hi[pl.ds(0, lanes)] = f_hi[pl.ds(flush_size, lanes)]
            return hbm_off + flush_size, buf_cnt - flush_size

        def _run_cond(state):
            q_start = state[0]
            return q_start < live_q

        def _run_seq_segment(state):
            (
                q_start,
                hbm_off,
                buf_cnt,
                total_emitted,
                l_start,
                l_end,
                r_start,
                r_end,
            ) = state
            cur_seq = plsc.load_gather(
                seq_buf, [jnp.full((lanes,), q_start, jnp.int32)]
            )[0]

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

            def _max_q_body(q_i, cur_max):
                rm = plsc.load_gather(rmax_buf, [jnp.full((lanes,), q_i, jnp.int32)])[0]
                return jnp.maximum(cur_max, rm)

            max_pos = lax.fori_loop(q_start, q_end, _max_q_body, jnp.int32(-1))
            max_pos = jnp.minimum(max_pos, jnp.int32(max_valid_pos))
            num_windows = jnp.where(
                max_pos >= 0,
                lax.shift_right_arithmetic(
                    max_pos + jnp.int32(window_size), jnp.int32(win_shift)
                ),
                jnp.int32(0),
            )

            def _win_body(w_idx, w_state):
                (
                    w_hbm_off,
                    w_buf_cnt,
                    w_total,
                    wl_s,
                    wl_e,
                    wr_s,
                    wr_e,
                ) = w_state
                w_lo = w_idx * window_size
                w_hi = jnp.minimum(
                    w_lo + jnp.int32(window_size), jnp.int32(max_valid_pos + 1)
                )
                # Only clear & scan up to the actual max_pos inside this window!
                win_lim = jnp.minimum(
                    jnp.int32(window_size), max_pos - w_lo + jnp.int32(1)
                )
                live_win_vecs = lax.shift_right_arithmetic(
                    win_lim + jnp.int32(lanes - 1), jnp.int32(lanes_shift)
                )

                # 1. Clear bitset table [0, live_win_vecs).
                z_i32 = jnp.zeros((lanes,), jnp.int32)

                def _clear_body(vi, _):
                    off = vi * lanes
                    mask_lo[pl.ds(off, lanes)] = z_i32
                    if use_hi:
                        assert mask_hi is not None
                        mask_hi[pl.ds(off, lanes)] = z_i32
                    return 0

                lax.fori_loop(0, live_win_vecs, _clear_body, 0)

                # 2. Double-buffered DMA + scatter for queries [q_start, q_end).
                n_seg_q = q_end - q_start

                def _tk_copy(q_abs, slot):
                    src_off = pl.multiple_of(q_abs * topk, hbm_align)
                    dst_off = pl.multiple_of(slot * topk, hbm_align)
                    return pltpu.make_async_copy(
                        topk_hbm_ref.at[pl.ds(src_off, topk)],
                        topk_buf.at[pl.ds(dst_off, topk)],
                        dma_sem.at[slot],
                    )

                _tk_copy(chunk_base + q_start, jnp.int32(0)).start()

                def _scatter_step(step_i, _):
                    q_i = q_start + step_i
                    cur_s = jnp.bitwise_and(step_i, 1)
                    nxt_s = 1 - cur_s

                    @pl.when(step_i + 1 < n_seg_q)
                    def _prefetch_q():
                        _tk_copy(chunk_base + q_i + 1, nxt_s).start()

                    _tk_copy(chunk_base + q_i, cur_s).wait()
                    buf_base = pl.multiple_of(cur_s * topk, hbm_align)

                    if use_hi:
                        is_hi_q = q_i >= 32
                        shift = jnp.where(is_hi_q, q_i - jnp.int32(32), q_i)
                        bit_vec = jnp.full(
                            (lanes,), lax.shift_left(jnp.int32(1), shift), jnp.int32
                        )

                        def _sc_lo(vi):
                            idx = topk_buf[pl.ds(buf_base + vi * lanes, lanes)]
                            ok = (idx >= w_lo) & (idx < w_hi)
                            off = jnp.where(ok, idx - w_lo, 0)
                            cur = plsc.load_gather(mask_lo, [off], mask=ok)
                            plsc.store_scatter(mask_lo, [off], cur | bit_vec, mask=ok)

                        def _sc_hi(vi):
                            assert mask_hi is not None
                            idx = topk_buf[pl.ds(buf_base + vi * lanes, lanes)]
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
                            idx = topk_buf[pl.ds(buf_base + vi * lanes, lanes)]
                            ok = (idx >= w_lo) & (idx < w_hi)
                            off = jnp.where(ok, idx - w_lo, 0)
                            cur = plsc.load_gather(mask_lo, [off], mask=ok)
                            plsc.store_scatter(mask_lo, [off], cur | bit_vec, mask=ok)

                        plsc.parallel_loop(0, topk_vecs, unroll=4)(_sc_only_lo)
                    return 0

                lax.fori_loop(0, n_seg_q, _scatter_step, 0)

                # 3. Scan bitset window, translate pos -> phys, compress & flush.
                lane_iota = lax.iota(jnp.int32, lanes)
                low16 = jnp.int32(0xFFFF)

                def _run_bucket_pass(bucket_mode: int, p_state):
                    # bucket_mode:
                    #  -1: all active (chunk_q=16)
                    #   0: left_only  (has_l & ~has_r)
                    #   1: both       (has_l & has_r)
                    #   2: right_only (~has_l & has_r)
                    def _scan_vec(vi, s_state):
                        s_hbm, s_cnt, s_tot = s_state
                        off = vi * lanes
                        ml = mask_lo[pl.ds(off, lanes)]
                        if use_hi:
                            assert mask_hi is not None
                            mh = mask_hi[pl.ds(off, lanes)]
                            has_l = ml != 0
                            has_r = mh != 0
                        else:
                            mh = None
                            if bucket_mode >= 0:
                                has_l = (ml & low16) != 0
                                has_r = lax.shift_right_logical(ml, jnp.int32(16)) != 0
                            else:
                                has_l = ml != 0
                                has_r = jnp.zeros((lanes,), jnp.bool_)

                        if bucket_mode == -1:
                            active = has_l
                        elif bucket_mode == 0:
                            active = has_l & jnp.logical_not(has_r)
                        elif bucket_mode == 1:
                            active = has_l & has_r
                        else:
                            active = jnp.logical_not(has_l) & has_r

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
                                phys_pg = plsc.load_gather(
                                    pt_buf, [pg_safe], mask=active
                                )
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

                    return lax.fori_loop(0, live_win_vecs, _scan_vec, p_state)

                if use_3bucket:
                    # Bucket 0: left_only
                    t0 = w_total
                    w_hbm_off, w_buf_cnt, t1 = _run_bucket_pass(
                        0, (w_hbm_off, w_buf_cnt, t0)
                    )
                    wl_s = jnp.where(t1 > t0, jnp.minimum(wl_s, t0), wl_s)
                    wl_e = jnp.where(t1 > t0, jnp.maximum(wl_e, t1), wl_e)

                    # Bucket 1: both
                    w_hbm_off, w_buf_cnt, t2 = _run_bucket_pass(
                        1, (w_hbm_off, w_buf_cnt, t1)
                    )
                    wl_s = jnp.where(t2 > t1, jnp.minimum(wl_s, t1), wl_s)
                    wl_e = jnp.where(t2 > t1, jnp.maximum(wl_e, t2), wl_e)
                    wr_s = jnp.where(t2 > t1, jnp.minimum(wr_s, t1), wr_s)
                    wr_e = jnp.where(t2 > t1, jnp.maximum(wr_e, t2), wr_e)

                    # Bucket 2: right_only
                    w_hbm_off, w_buf_cnt, t3 = _run_bucket_pass(
                        2, (w_hbm_off, w_buf_cnt, t2)
                    )
                    wr_s = jnp.where(t3 > t2, jnp.minimum(wr_s, t2), wr_s)
                    wr_e = jnp.where(t3 > t2, jnp.maximum(wr_e, t3), wr_e)
                    w_total = t3
                else:
                    t0 = w_total
                    w_hbm_off, w_buf_cnt, t1 = _run_bucket_pass(
                        -1, (w_hbm_off, w_buf_cnt, t0)
                    )
                    wl_s = jnp.where(t1 > t0, jnp.minimum(wl_s, t0), wl_s)
                    wl_e = jnp.where(t1 > t0, jnp.maximum(wl_e, t1), wl_e)
                    w_total = t1

                return w_hbm_off, w_buf_cnt, w_total, wl_s, wl_e, wr_s, wr_e

            (
                hbm_off,
                buf_cnt,
                total_emitted,
                l_start,
                l_end,
                r_start,
                r_end,
            ) = lax.fori_loop(
                0,
                num_windows,
                _win_body,
                (hbm_off, buf_cnt, total_emitted, l_start, l_end, r_start, r_end),
            )
            return (
                q_end,
                hbm_off,
                buf_cnt,
                total_emitted,
                l_start,
                l_end,
                r_start,
                r_end,
            )

        (
            _,
            final_hbm_off,
            final_cnt,
            total_emitted,
            l_start,
            l_end,
            r_start,
            r_end,
        ) = lax.while_loop(
            _run_cond,
            _run_seq_segment,
            (
                jnp.int32(0),
                jnp.int32(0),
                jnp.int32(0),
                jnp.int32(0),
                jnp.int32(UNION_INVALID_KEY),
                jnp.int32(0),
                jnp.int32(UNION_INVALID_KEY),
                jnp.int32(0),
            ),
        )

        # Flush final tail (< flush_size), zeroing unused phys & mask slots so
        # `dsa_gather_native_sc` and TC attention never touch garbage indices.
        @pl.when(final_cnt > 0)
        def _flush_tail():
            pad_vecs = lax.shift_right_arithmetic(
                final_cnt + jnp.int32(lanes - 1), jnp.int32(lanes_shift)
            )
            pad_end = lax.shift_left(pad_vecs, jnp.int32(lanes_shift))
            z_i32 = jnp.zeros((lanes,), jnp.int32)
            tail_vec = pad_end - jnp.int32(lanes)
            lane_mask = (tail_vec + lax.iota(jnp.int32, lanes)) < final_cnt
            f_phys[pl.ds(tail_vec, lanes)] = jnp.where(
                lane_mask, f_phys[pl.ds(tail_vec, lanes)], z_i32
            )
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
                f_phys[pl.ds(off, lanes)] = z_i32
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

        # Pack metadata into lanes 0..4 of len_buf:
        # [u_len, l_start, l_end, r_start, r_end, 0, ...]
        li = lax.iota(jnp.int32, lanes)
        meta_lanes = jnp.zeros((lanes,), jnp.int32)
        meta_lanes = jnp.where(li == 0, total_emitted, meta_lanes)
        meta_lanes = jnp.where(li == 1, l_start, meta_lanes)
        meta_lanes = jnp.where(li == 2, l_end, meta_lanes)
        meta_lanes = jnp.where(li == 3, r_start, meta_lanes)
        meta_lanes = jnp.where(li == 4, r_end, meta_lanes)
        len_buf[pl.ds(0, lanes)] = meta_lanes
        _push_out(len_buf, out_meta_hbm_ref.at[pl.ds(c_meta_off, hbm_align)])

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
    fallback_on_overflow: bool = True,
    min_tokens: int = 0,
) -> UnionPlan:
    """Fast SparseCore direct-bitset token-level dedup with zero post-SC TC pass."""
    num_tokens, topk = topk_indices.shape
    num_chunks = num_tokens // chunk_q
    chunk_slots = chunk_q * topk
    flush_size = UNION_SC_FLUSH
    cap_limit = UNION_SC_CAP_64 if chunk_q > 32 else UNION_SC_CAP_32
    u_cap = min(cap_limit, int(cdiv(chunk_slots, flush_size)) * flush_size)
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
        max_valid_pos = pages_per_seq * page_size - 1
        padded_pps = max(hbm_align, int(cdiv(pages_per_seq, hbm_align)) * hbm_align)
        page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
        if padded_pps > pages_per_seq:
            page_table = jnp.pad(
                page_table, ((0, 0), (0, padded_pps - pages_per_seq)), constant_values=0
            )
        page_table_flat = page_table.reshape(-1)
    else:
        max_valid_pos = total_num_pages * page_size - 1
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

    window_size = UNION_SC_WINDOW if use_hi else UNION_SC_WINDOW * 2
    scratch_types: dict[str, Any] = {
        "mask_lo": pltpu.VMEM((window_size,), jnp.int32),
        "topk_buf": pltpu.VMEM((2 * topk,), jnp.int32),
        "pt_buf": pltpu.VMEM((padded_pps,), jnp.int32),
        "seq_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "rmax_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "meta_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "f_phys": pltpu.VMEM((flush_size + lanes,), jnp.int32),
        "f_lo": pltpu.VMEM((flush_size + lanes,), jnp.int32),
        "len_buf": pltpu.VMEM((hbm_align,), jnp.int32),
        "dma_sem": pltpu.SemaphoreType.DMA((2,)),
    }
    if use_hi:
        scratch_types["mask_hi"] = pltpu.VMEM((window_size,), jnp.int32)
        scratch_types["f_hi"] = pltpu.VMEM((flush_size + lanes,), jnp.int32)

    meta_vec = jnp.full(
        (hbm_align,), jnp.asarray(token_end, jnp.int32), dtype=jnp.int32
    )
    topk_3d = topk_indices.reshape(num_chunks, chunk_q, topk)
    safe_topk_3d = jnp.where(
        topk_3d <= jnp.int32(max_valid_pos), topk_3d, jnp.int32(-1)
    )
    row_max_2d = jnp.max(safe_topk_3d, axis=-1).astype(jnp.int32)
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
        max_valid_pos=max_valid_pos,
        min_tokens=min_tokens,
        use_hi=use_hi,
    )
    out_phys_flat, out_lo_flat, out_hi_flat, out_meta_flat = core_map_helper.kernel(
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
    meta_2d = out_meta_flat.reshape(num_chunks, hbm_align)
    u_lens = meta_2d[:, 0]
    l_start = meta_2d[:, 1]
    l_end = meta_2d[:, 2]
    r_start = meta_2d[:, 3]
    r_end = meta_2d[:, 4]

    if chunk_q == 16:
        u_masks = out_lo[:, None, :]
        sg_starts = l_start[:, None]
        sg_ends = l_end[:, None]
    elif chunk_q == 32:
        u_masks = out_lo[:, None, :]
        sg_starts = jnp.stack([l_start, r_start], axis=1)
        sg_ends = jnp.stack([l_end, r_end], axis=1)
    else:
        out_hi = lax.bitcast_convert_type(out_hi_flat, jnp.uint32).reshape(
            num_chunks, u_cap
        )
        u_masks = jnp.stack([out_lo, out_hi], axis=1)
        sg_starts = jnp.stack([l_start, l_start, r_start, r_start], axis=1)
        sg_ends = jnp.stack([l_end, l_end, r_end, r_end], axis=1)

    sc_plan = UnionPlan(
        u_phys=out_phys,
        u_masks=u_masks,
        u_lens=u_lens,
        sg_starts=sg_starts,
        sg_ends=sg_ends,
    )

    if fallback_on_overflow and chunk_slots > u_cap:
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
    static_argnames=(
        "page_size",
        "total_num_pages",
        "chunk_q",
        "subgroup_q",
        "fallback_on_overflow",
        "min_tokens",
    ),
)
def _prepare_union_plan_impl(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]
    *,
    page_size: int,
    total_num_pages: int,
    chunk_q: int = UNION_CHUNK_Q,
    subgroup_q: int = UNION_SUBGROUP_Q,
    fallback_on_overflow: bool = True,
    min_tokens: int = 0,
) -> UnionPlan:
    if _has_sparsecore_v7() and topk_indices.shape[1] % 128 == 0:
        return _prepare_union_plan_sc(
            topk_indices,
            page_indices,
            cu_q_lens,
            token_end,
            page_size=page_size,
            total_num_pages=total_num_pages,
            chunk_q=chunk_q,
            subgroup_q=subgroup_q,
            fallback_on_overflow=fallback_on_overflow,
            min_tokens=min_tokens,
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


def prepare_union_plan_for_step(
    topk_indices: jax.Array,  # i32[num_tokens, topk]
    page_indices: jax.Array | None,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    page_size: int,
    total_num_pages: int,
    chunk_q: int = UNION_CHUNK_Q,
    subgroup_q: int = UNION_SUBGROUP_Q,
    fallback_on_overflow: bool = True,
    min_tokens: int = 0,
) -> UnionPlan:
    """Trace-memoized union plan keyed on step-level `(topk, page, cu_q, dist)`."""
    cfg = (
        page_size,
        total_num_pages,
        chunk_q,
        subgroup_q,
        fallback_on_overflow,
        min_tokens,
    )
    trace_obj = getattr(topk_indices, "_trace", None)
    if trace_obj is not None:
        cached = _lookup_trace_plan(
            trace_obj, topk_indices, page_indices, cu_q_lens, distribution, cfg
        )
        if cached is not None:
            return cached

    token_end = cu_q_lens[distribution[2]]
    plan = prepare_union_plan(
        topk_indices,
        page_indices,
        cu_q_lens,
        token_end,
        page_size=page_size,
        total_num_pages=total_num_pages,
        chunk_q=chunk_q,
        subgroup_q=subgroup_q,
        fallback_on_overflow=fallback_on_overflow,
        min_tokens=min_tokens,
    )
    if trace_obj is not None:
        _store_trace_plan(
            trace_obj, topk_indices, page_indices, cu_q_lens, distribution, cfg, plan
        )
    return plan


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
    fallback_on_overflow: bool = True,
    min_tokens: int = 0,
) -> UnionPlan:
    """Computes (or reuses within the active trace) the token-level union plan."""
    num_tokens, _ = topk_indices.shape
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

    cfg = (
        page_size,
        total_num_pages,
        chunk_q,
        subgroup_q,
        fallback_on_overflow,
        min_tokens,
    )
    trace_obj = getattr(topk_indices, "_trace", None)
    if trace_obj is not None:
        cached = _lookup_trace_plan(
            trace_obj, topk_indices, page_indices, cu_q_lens, token_end, cfg
        )
        if cached is not None:
            return cached

    plan = _prepare_union_plan_impl(
        topk_indices,
        page_indices,
        cu_q_lens,
        token_end,
        page_size=page_size,
        total_num_pages=total_num_pages,
        chunk_q=chunk_q,
        subgroup_q=subgroup_q,
        fallback_on_overflow=fallback_on_overflow,
        min_tokens=min_tokens,
    )
    if trace_obj is not None:
        _store_trace_plan(
            trace_obj, topk_indices, page_indices, cu_q_lens, token_end, cfg, plan
        )
    return plan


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
    sg_starts_ref,  # i32[mega_chunks, num_subgroups]
    sg_ends_ref,  # i32[mega_chunks, num_subgroups]
    q_bounds_ref,  # i32[2] = (mega_start_q, token_end)
    # HBM inputs
    q_nope_hbm_ref,  # bf16[total_tokens, num_heads, nope_dim]
    q_pe_hbm_ref,  # bf16[total_tokens, num_heads, rope_dim]
    kv_nope_hbm_ref,  # u32[mega_chunks, u_tile, 128]
    kv_rope_hbm_ref,  # u32[mega_chunks, u_tile // rope_pack, 128]
    mask_hbm_ref,  # u32[mega_chunks, 8, u_tile]
    # HBM outputs (no aliasing with q_nope_hbm_ref -> zero copy.q_hbm_ref!)
    o_out_hbm_ref,  # bf16[mega_q, num_heads, nope_dim]
    lse_out_hbm_ref,  # f32[mega_q, num_heads, 1]
    # VMEM scratch
    q_nope_vmem_ref,  # bf16[chunk_q, num_heads, nope_dim] (also output staging)
    q_pe_vmem_ref,  # bf16[chunk_q, num_heads, rope_dim]
    q_full_vmem_ref,  # bf16 or fp8 [chunk_q, num_heads, 640] (pre-scaled once!)
    q_scale_vmem_ref,  # f32[chunk_q, num_heads, 1] (used in fp8 QK mode)
    o_acc_vmem_ref,  # f32[chunk_q, num_heads, nope_dim]
    m_vmem_ref,  # f32[num_subgroups, q_sub_iters, q_sub_rows, 1]
    l_lanes_vmem_ref,  # f32[num_subgroups, q_sub_iters, q_sub_rows, 128]
    bkv_nope_x2_ref,  # u32[2, kv_block, 128]
    bkv_rope_x2_ref,  # u32[2, kv_block // rope_pack, 128]
    bmask_x2_ref,  # u32[2, 8, kv_block]
    blse_vmem_ref,  # f32[chunk_q, num_heads, 1]
    sems_ref,  # DMA semaphores [4, 2]
    *,
    sm_scale: float,
    k_scale: float,
    chunk_q: int,
    subgroup_q: int,
    q_sub_tokens: int,
    kv_block: int,
    rope_pack: int,
    compute_mode: str,
    emit_lse: bool,
):
    """Pallas TPU kernel executing 16Q Block Union attention with VPU/MXU opts."""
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
    use_fp8_qk = compute_mode == "fp8"
    use_fp8_pv = compute_mode in ("fp8", "bf16_fp8pv")
    p_log2_shift = _FP8_P_LOG2_SHIFT if use_fp8_pv else 0.0
    o_final_scale = k_scale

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

    def _unpack_kv_tile_fp8(slot, bi):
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
        return jnp.where(k_pos < u_len, kv, 0)

    def _write_empty_chunk():
        q_nope_vmem_ref[...] = jnp.zeros((chunk_q, num_heads, nope_dim), dtype=q_dtype)
        cp_o = pltpu.make_async_copy(
            q_nope_vmem_ref,
            o_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
            sems_ref.at[3, 0],
        )
        cp_o.start()
        if emit_lse:
            blse_vmem_ref[...] = jnp.full(
                (chunk_q, num_heads, 1), -jnp.inf, dtype=jnp.float32
            )
            cp_l = pltpu.make_async_copy(
                blse_vmem_ref,
                lse_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
                sems_ref.at[3, 1],
            )
            cp_l.start()
            cp_o.wait()
            cp_l.wait()
        else:
            cp_o.wait()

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

        # 2. Overlap first KV block DMA with Q DMA. No prologue o_acc zero-fill!
        num_kv_blocks = cdiv(u_len, kv_block)
        _start_fetch_kv(jnp.int32(0), jnp.int32(0))

        cp_qn.wait()
        cp_qp.wait()

        # Pre-build concatenated, padded, and pre-scaled Q ONCE outside KV loop!
        for t_blk in range(0, chunk_q, q_sub_tokens):
            qn = q_nope_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :].astype(jnp.float32)
            qp = q_pe_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :].astype(jnp.float32)
            qf = jnp.concatenate([qn, qp], axis=-1)
            if qf.shape[-1] < head_dim:
                qf = jnp.pad(qf, ((0, 0), (0, 0), (0, head_dim - qf.shape[-1])))
            if use_fp8_qk:
                q_absmax = jnp.maximum(
                    jnp.max(jnp.abs(qf), axis=-1, keepdims=True), 1e-6
                )
                q_sc = q_absmax * (1.0 / _FP8_Q_MAX)
                q_full_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :] = (
                    qf * pl.reciprocal(q_sc, approx=True)
                ).astype(jnp.float8_e4m3fn)
                q_scale_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :] = q_sc * scale_log2
            else:
                q_full_vmem_ref[pl.ds(t_blk, q_sub_tokens), :, :] = (
                    qf * scale_log2
                ).astype(jnp.bfloat16)

        # Static 1-hot query bit columns at per-token granularity (q_sub_tokens, 1)
        # instead of (q_sub_tokens * num_heads, 1) -> 64x fewer VPU bit-ops!
        tok_iota = lax.broadcasted_iota(jnp.int32, (q_sub_tokens, 1), 0)
        tok_bit_cols_lo = [
            jnp.uint32(1)
            << (jnp.int32(qs * q_sub_tokens) + tok_iota).astype(jnp.uint32)
            for qs in range(q_sub_iters)
        ]
        tok_bit_cols_hi = [
            jnp.uint32(1)
            << (jnp.int32(16 + qs * q_sub_tokens) + tok_iota).astype(jnp.uint32)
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
            kv_fp8 = _unpack_kv_tile_fp8(cur, bi)  # fp8[kv_block, 640]
            kv_k = kv_fp8 if use_fp8_qk else kv_fp8.astype(jnp.bfloat16)
            kv_v = kv_fp8[:, :nope_dim] if use_fp8_pv else kv_k[:, :nope_dim]

            b_lo = bi * kv_block
            b_hi = b_lo + kv_block
            # Apply k_in_range ONCE on the 1-row mask word (not on [M, kv_block]).
            k_in_range_1d = (
                b_lo + lax.broadcasted_iota(jnp.int32, (1, kv_block), 1)
            ) < u_len
            m_word0 = jnp.where(
                k_in_range_1d, bmask_x2_ref[cur, pl.ds(0, 1), :], jnp.uint32(0)
            )
            m_word1 = (
                jnp.where(
                    k_in_range_1d, bmask_x2_ref[cur, pl.ds(1, 1), :], jnp.uint32(0)
                )
                if chunk_q > 32
                else None
            )

            for sg in range(num_subgroups):
                sg_s = sg_starts_ref[c, sg]
                sg_e = sg_ends_ref[c, sg]
                active = (b_lo < sg_e) & (b_hi > sg_s)

                @pl.when(active)
                def _attend_sg(sg=sg, sg_s=sg_s):
                    is_first = b_lo <= sg_s
                    mask_word = m_word0 if sg < 2 else m_word1
                    assert mask_word is not None
                    bit_cols = tok_bit_cols_lo if (sg % 2 == 0) else tok_bit_cols_hi

                    def _run_sg_iters(first_block: bool):
                        prev_p = None
                        prev_alpha = None
                        prev_t0 = 0
                        for qs in range(q_sub_iters):
                            t0 = sg * subgroup_q + qs * q_sub_tokens
                            q_sub = q_full_vmem_ref[
                                pl.ds(t0, q_sub_tokens), :, :
                            ].reshape(q_sub_rows, head_dim)
                            s = jnp.einsum(
                                "md,nd->mn",
                                q_sub,
                                kv_k,
                                preferred_element_type=jnp.float32,
                            )
                            if use_fp8_qk:
                                q_sc_sub = q_scale_vmem_ref[
                                    pl.ds(t0, q_sub_tokens), :, :
                                ].reshape(q_sub_rows, 1)
                                s = s * q_sc_sub

                            valid_tok = (mask_word & bit_cols[qs]) != 0
                            valid = jnp.broadcast_to(
                                valid_tok[:, None, :],
                                (q_sub_tokens, num_heads, kv_block),
                            ).reshape(q_sub_rows, kv_block)
                            s = jnp.where(valid, s, _MASK_NEG_SCORE)

                            s_max = jnp.max(s, axis=1, keepdims=True)
                            if first_block:
                                m_new = jnp.maximum(_INIT_MAX_SCORE, s_max)
                                p = jnp.exp2(
                                    s - (m_new - p_log2_shift)
                                    if use_fp8_pv
                                    else s - m_new
                                )
                                lanes_p = p[:, :128]
                                for loff in range(128, kv_block, 128):
                                    lanes_p = lanes_p + p[:, loff : loff + 128]
                                l_lanes_vmem_ref[sg, qs] = lanes_p
                                alpha = None
                            else:
                                m_prev = m_vmem_ref[sg, qs]
                                m_new = jnp.maximum(m_prev, s_max)
                                p = jnp.exp2(
                                    s - (m_new - p_log2_shift)
                                    if use_fp8_pv
                                    else s - m_new
                                )
                                alpha = jnp.exp2(m_prev - m_new)
                                lanes_p = p[:, :128]
                                for loff in range(128, kv_block, 128):
                                    lanes_p = lanes_p + p[:, loff : loff + 128]
                                l_lanes_vmem_ref[sg, qs] = (
                                    alpha * l_lanes_vmem_ref[sg, qs] + lanes_p
                                )
                            m_vmem_ref[sg, qs] = m_new

                            p_mat = (
                                p.astype(jnp.float8_e4m3fn)
                                if use_fp8_pv
                                else p.astype(jnp.bfloat16)
                            )

                            if prev_p is not None:
                                pv = jnp.einsum(
                                    "mn,nd->md",
                                    prev_p,
                                    kv_v,
                                    preferred_element_type=jnp.float32,
                                )
                                if first_block:
                                    o_acc_vmem_ref[
                                        pl.ds(prev_t0, q_sub_tokens), :, :
                                    ] = pv.reshape(q_sub_tokens, num_heads, nope_dim)
                                else:
                                    assert prev_alpha is not None
                                    o_prev = o_acc_vmem_ref[
                                        pl.ds(prev_t0, q_sub_tokens), :, :
                                    ].reshape(q_sub_rows, nope_dim)
                                    o_acc_vmem_ref[
                                        pl.ds(prev_t0, q_sub_tokens), :, :
                                    ] = (prev_alpha * o_prev + pv).reshape(
                                        q_sub_tokens, num_heads, nope_dim
                                    )

                            prev_p = p_mat
                            prev_alpha = alpha
                            prev_t0 = t0

                        assert prev_p is not None
                        pv = jnp.einsum(
                            "mn,nd->md",
                            prev_p,
                            kv_v,
                            preferred_element_type=jnp.float32,
                        )
                        if first_block:
                            o_acc_vmem_ref[pl.ds(prev_t0, q_sub_tokens), :, :] = (
                                pv.reshape(q_sub_tokens, num_heads, nope_dim)
                            )
                        else:
                            assert prev_alpha is not None
                            o_prev = o_acc_vmem_ref[
                                pl.ds(prev_t0, q_sub_tokens), :, :
                            ].reshape(q_sub_rows, nope_dim)
                            o_acc_vmem_ref[pl.ds(prev_t0, q_sub_tokens), :, :] = (
                                prev_alpha * o_prev + pv
                            ).reshape(q_sub_tokens, num_heads, nope_dim)

                    pl.when(is_first)(lambda: _run_sg_iters(True))
                    pl.when(jnp.logical_not(is_first))(lambda: _run_sg_iters(False))

            return 0

        lax.fori_loop(0, num_kv_blocks, kv_body, 0)

        # 4. Finalize O and (when requested) LSE directly into [chunk_q, H, 1]
        # with zero per-token transpose loops, then stream out to HBM.
        for sg in range(num_subgroups):
            sg_has_any = sg_ends_ref[c, sg] > sg_starts_ref[c, sg]

            def _fin_active(sg=sg):
                for qs in range(q_sub_iters):
                    t0 = sg * subgroup_q + qs * q_sub_tokens
                    l_fin = jnp.sum(l_lanes_vmem_ref[sg, qs], axis=1, keepdims=True)
                    has_mass = l_fin > 0.0
                    l_safe = jnp.where(has_mass, l_fin, 1.0)
                    o_raw = o_acc_vmem_ref[pl.ds(t0, q_sub_tokens), :, :].reshape(
                        q_sub_rows, nope_dim
                    )
                    if o_final_scale != 1.0:
                        o_raw = o_raw * o_final_scale
                    o_norm = (
                        lax.div(o_raw, l_safe)
                        if q_dtype == jnp.float32
                        else o_raw * pl.reciprocal(l_safe, approx=True)
                    )
                    o_norm = jnp.where(has_mass, o_norm, 0.0).astype(q_dtype)
                    q_nope_vmem_ref[pl.ds(t0, q_sub_tokens), :, :] = o_norm.reshape(
                        q_sub_tokens, num_heads, nope_dim
                    )

                    if emit_lse:
                        m_fin = m_vmem_ref[sg, qs]
                        m_eff = (m_fin - p_log2_shift) if use_fp8_pv else m_fin
                        lse_col = jnp.where(
                            has_mass, m_eff * _LN2 + jnp.log(l_safe), -jnp.inf
                        )
                        blse_vmem_ref[pl.ds(t0, q_sub_tokens), :, :] = lse_col.reshape(
                            q_sub_tokens, num_heads, 1
                        )

            def _fin_empty(sg=sg):
                t0 = sg * subgroup_q
                q_nope_vmem_ref[pl.ds(t0, subgroup_q), :, :] = jnp.zeros(
                    (subgroup_q, num_heads, nope_dim), dtype=q_dtype
                )
                if emit_lse:
                    blse_vmem_ref[pl.ds(t0, subgroup_q), :, :] = jnp.full(
                        (subgroup_q, num_heads, 1), -jnp.inf, dtype=jnp.float32
                    )

            pl.when(sg_has_any)(_fin_active)
            pl.when(jnp.logical_not(sg_has_any))(_fin_empty)

        cp_o = pltpu.make_async_copy(
            q_nope_vmem_ref,
            o_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
            sems_ref.at[3, 0],
        )
        cp_o.start()
        if emit_lse:
            cp_l = pltpu.make_async_copy(
                blse_vmem_ref,
                lse_out_hbm_ref.at[pl.ds(c * chunk_q, chunk_q), :, :],
                sems_ref.at[3, 1],
            )
            cp_l.start()
            cp_o.wait()
            cp_l.wait()
        else:
            cp_o.wait()

    live_chunk = (chunk_start_q < token_end) & (u_len > 0)
    pl.when(live_chunk)(_run_chunk)
    pl.when(jnp.logical_not(live_chunk))(_write_empty_chunk)


def _run_union_tile_tpu(
    q_nope: jax.Array,  # bf16[total_tokens, H, 512]
    q_pe: jax.Array,  # bf16[total_tokens, H, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    tile_phys: jax.Array,  # i32[mega_chunks, u_tile]
    tile_masks: jax.Array,  # u32[mega_chunks, mask_words, u_tile]
    tile_u_lens: jax.Array,  # i32[mega_chunks]
    tile_sg_starts: jax.Array,  # i32[mega_chunks, num_subgroups]
    tile_sg_ends: jax.Array,  # i32[mega_chunks, num_subgroups]
    *,
    mega_start_q: int,
    token_end: jax.Array,
    sm_scale: float,
    k_scale: float,
    chunk_q: int,
    subgroup_q: int,
    kv_block: int,
    q_sub_tokens_override: int | None,
    compute_mode: str,
    emit_lse: bool,
    vmem_limit_bytes: int,
    unified: bool,
    sparsecore_gather_ring_slots: int,
    sparsecore_gather_step_rows: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Gathers one `U_tile` slice via SparseCore and attends on TensorCore."""
    mega_chunks, u_tile = tile_phys.shape
    mask_words = tile_masks.shape[1]
    num_subgroups = chunk_q // subgroup_q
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

    if mask_words < 8:
        mask_padded = jnp.pad(
            tile_masks, ((0, 0), (0, 8 - mask_words), (0, 0)), constant_values=0
        )
    else:
        mask_padded = tile_masks

    if q_sub_tokens_override is not None:
        q_sub_tokens = min(subgroup_q, q_sub_tokens_override)
    else:
        q_sub_tokens = min(subgroup_q, max(1, 512 // num_heads))
    while subgroup_q % q_sub_tokens != 0:
        q_sub_tokens //= 2
    q_sub_iters = subgroup_q // q_sub_tokens
    q_sub_rows = q_sub_tokens * num_heads
    q_full_dtype = jnp.float8_e4m3fn if compute_mode == "fp8" else jnp.bfloat16

    scratch_shapes = [
        pltpu.VMEM((chunk_q, num_heads, nope_dim), q_nope.dtype),  # q_nope + bo
        pltpu.VMEM((chunk_q, num_heads, rope_dim), q_pe.dtype),  # q_pe
        pltpu.VMEM((chunk_q, num_heads, 640), q_full_dtype),  # q_full
        pltpu.VMEM((chunk_q, num_heads, 1), jnp.float32),  # q_scale
        pltpu.VMEM((chunk_q, num_heads, nope_dim), jnp.float32),  # o_acc
        pltpu.VMEM((num_subgroups, q_sub_iters, q_sub_rows, 1), jnp.float32),  # m
        pltpu.VMEM((num_subgroups, q_sub_iters, q_sub_rows, 128), jnp.float32),  # l
        pltpu.VMEM((2, kv_block, 128), jnp.uint32),  # bkv_nope_x2
        pltpu.VMEM((2, kv_block // rope_pack, 128), jnp.uint32),  # bkv_rope_x2
        pltpu.VMEM((2, 8, kv_block), jnp.uint32),  # bmask_x2
        pltpu.VMEM((chunk_q, num_heads, 1), jnp.float32),  # blse
        pltpu.SemaphoreType.DMA((4, 2)),  # sems
    ]
    scalar_prefetches = (
        tile_u_lens.astype(jnp.int32),
        tile_sg_starts.astype(jnp.int32),
        tile_sg_ends.astype(jnp.int32),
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
        f"kb{kv_block}_qs{q_sub_tokens}_{compute_mode}_mc{mega_chunks}"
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
        compute_mode=compute_mode,
        emit_lse=emit_lse,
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
                jax.ShapeDtypeStruct((mega_q, num_heads, 1), jnp.float32),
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
    return o_out, lse_out[..., 0]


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


def _unpack_submasks_for_ref(
    tile_masks: jax.Array,  # u32[mega_chunks, mask_words, u_tile]
    num_subgroups: int,
) -> jax.Array:
    """Expands packed 32-bit membership words to `[mega, num_subgroups, u_tile]`."""
    lo = tile_masks[:, 0, :]
    parts = [lo & jnp.uint32(0xFFFF)]
    if num_subgroups >= 2:
        parts.append(lo >> jnp.uint32(16))
    if num_subgroups >= 4:
        hi = tile_masks[:, 1, :]
        parts.append(hi & jnp.uint32(0xFFFF))
        parts.append(hi >> jnp.uint32(16))
    return jnp.stack(parts, axis=1)


def _run_union_tile_reference(
    q_nope: jax.Array,  # [total_tokens, H, 512]
    q_pe: jax.Array,  # [total_tokens, H, 64]
    cache_kv_nope: jax.Array,
    cache_kv_rope: jax.Array | None,
    tile_phys: jax.Array,  # i32[mega_chunks, u_tile]
    tile_masks: jax.Array,  # u32[mega_chunks, mask_words, u_tile]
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
    num_subgroups = chunk_q // subgroup_q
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
    sub_masks = _unpack_submasks_for_ref(tile_masks, num_subgroups)
    q_bits = (jnp.uint32(1) << jnp.arange(subgroup_q, dtype=jnp.uint32))[
        None, None, :, None
    ]
    valid = ((sub_masks[:, :, None, :] & q_bits) != 0) & k_in_range[:, None, None, :]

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
    """Whether the token-level 16Q/32Q/64Q union prefill path applies cleanly."""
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
        "compute_mode",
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
    compute_mode: str = "bf16",
    mega_chunks: int = UNION_MEGA_CHUNKS,
    vmem_limit_bytes: int = sparse_kernel.DEFAULT_VMEM_LIMIT_BYTES,
    sparsecore_gather_ring_slots: int = (
        sparse_kernel.DEFAULT_SPARSECORE_GATHER_RING_SLOTS
    ),
    sparsecore_gather_step_rows: int | None = None,
    use_pallas: bool | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Token-level 16Q Block Union + 32Q/64Q SC Chunk Dedup Sparse MLA Prefill."""
    unified = cache_layout == sparse_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    page_size = cache_kv_nope.shape[1] * 8 // 9 if unified else cache_kv_nope.shape[1]
    total_num_pages = cache_kv_nope.shape[0]
    token_end = cu_q_lens[distribution[2]]

    if u_tile % kv_block != 0 or u_tile % native_sc_gather.OCCURRENCES_PER_ATOM != 0:
        raise ValueError(
            f"u_tile ({u_tile}) must be divisible by kv_block ({kv_block}) and "
            f"{native_sc_gather.OCCURRENCES_PER_ATOM}"
        )
    if kv_block % 128 != 0:
        raise ValueError(f"kv_block ({kv_block}) must be divisible by 128")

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

    u_phys, u_masks, u_lens, sg_starts, sg_ends = plan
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
        m_sg_s: jax.Array,
        m_sg_e: jax.Array,
        *,
        barrier_cache: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        start_u = tile_idx * jnp.int32(u_tile)
        t_phys = lax.dynamic_slice_in_dim(m_phys, start_u, u_tile, axis=1)
        t_masks = lax.dynamic_slice_in_dim(m_masks, start_u, u_tile, axis=2)
        t_lens = jnp.clip(m_lens - start_u, 0, u_tile).astype(jnp.int32)
        t_sg_s = jnp.clip(m_sg_s - start_u, 0, u_tile).astype(jnp.int32)
        t_sg_e = jnp.clip(m_sg_e - start_u, 0, u_tile).astype(jnp.int32)
        mega_start_q = mega_idx * eff_mega * chunk_q
        kv_nope_tile = (
            lax.optimization_barrier(cache_kv_nope)
            if (barrier_cache and unified)
            else cache_kv_nope
        )
        if run_pallas:
            return _run_union_tile_tpu(
                q_nope,
                q_pe,
                kv_nope_tile,
                cache_kv_rope,
                t_phys,
                t_masks,
                t_lens,
                t_sg_s,
                t_sg_e,
                mega_start_q=mega_start_q,
                token_end=token_end,
                sm_scale=sm_scale,
                k_scale=k_scale,
                chunk_q=chunk_q,
                subgroup_q=subgroup_q,
                kv_block=kv_block,
                q_sub_tokens_override=q_sub_tokens,
                compute_mode=compute_mode,
                emit_lse=True,
                vmem_limit_bytes=vmem_limit_bytes,
                unified=unified,
                sparsecore_gather_ring_slots=sparsecore_gather_ring_slots,
                sparsecore_gather_step_rows=sparsecore_gather_step_rows,
            )
        return _run_union_tile_reference(
            q_nope,
            q_pe,
            kv_nope_tile,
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
        m_sg_s = sg_starts[c0:c1]
        m_sg_e = sg_ends[c0:c1]

        out_acc, lse_acc = _run_tile(
            m_idx, jnp.int32(0), m_phys, m_masks, m_lens, m_sg_s, m_sg_e
        )

        max_u = jnp.max(m_lens)
        num_outer = jnp.asarray(cdiv(max_u, u_tile), dtype=jnp.int32)

        def _overflow_pass(
            carry,
            *,
            _m_idx=m_idx,
            _m_phys=m_phys,
            _m_masks=m_masks,
            _m_lens=m_lens,
            _m_sg_s=m_sg_s,
            _m_sg_e=m_sg_e,
            _num_outer=num_outer,
        ):
            def _tile_step(t_idx, state):
                cur_o, cur_lse = state
                # Keep `cache_kv_nope` in its 128-minor 3D layout across the
                # while-loop boundary so XLA WhileLoopInvariantCodeMotion
                # never hoists `reshape(-1, 144)` into a 2D T(8,128) copy
                # (+10.8 ms/layer on 3.26 GB unified caches).
                t_o, t_lse = _run_tile(
                    _m_idx,
                    t_idx,
                    _m_phys,
                    _m_masks,
                    _m_lens,
                    _m_sg_s,
                    _m_sg_e,
                    barrier_cache=True,
                )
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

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
"""Fused SparseCore MoE prefill routing, permute-index build, and route compaction.

Opt-in via ``ERGO_SP_FUSED_MOE_ROUTE=1`` (default off). Replaces five sequential
TensorCore/XLA stages on every EP MoE prefill layer with a single 2-pass
16-subcore TPU7x SparseCore kernel:

  1. ``route_replicated_prefill_experts`` ``[T, K, E_local]`` broadcast match +
     ``argmax`` (replaced by 1-cycle ``plsc.load_gather`` on 256-entry VMEM LUTs
     plus exact bit-identical uint32 bit-mix hash).
  2. Layout copies / reshapes of ``[T, K]`` routing tensors.
  3. ``_counting_sort_positions`` ``[B, 513, 33]`` one-hot triangular matmul.
  4. ``jax.lax.sort`` on packed ``[T * K]`` keys.
  5. ``ragged_gather_reduce_v3._prepare_route_metadata`` boolean ``jnp.argsort``
     + 4x ``take_along_axis`` compaction.

Produces 100% 0-ULP bit-exact, deterministic stable-sort-order outputs:
``(group_sizes, token_indices_sorted, route_metadata, route_weights, route_counts)``
matching the stock TensorCore + ``ragged_gather_reduce_v3`` contract verbatim.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

_LANES = 16
_NUM_SUBCORES = 16
_TOKEN_BLOCK = 64
_TOKEN_SUBCHUNK = 16
_ROUTE_INDEX_BITS = 20
_MAX_LOCAL_EXPERTS = 64
# ragged_gather_v2 reads token_indices_sorted in 2048-entry SparseCore blocks
# (64 * 32 on TPU7x) with disable_bounds_checks=True; zeroing the strictly
# disjoint tail [total_valid .. cdiv(total_valid, 2048) * 2048) keeps every
# unmasked indirect gather strictly in-bounds with zero WAW race vs Pass 2.
_GATHER_TAIL_ALIGN = 2048


def _align_to(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def can_use_sc_moe_route_and_compact(
    num_tokens: int,
    topk: int,
    local_num_experts: int,
    num_row_partitions: int,
    *,
    e_tot: int | None = None,
    tpu_info=None,
    token_block: int = _TOKEN_BLOCK,
) -> bool:
    """Return True iff the TPU7x SparseCore fused route/compact kernel applies."""
    if tpu_info is None:
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            return False
    sc_info = get_sparse_core_info(tpu_info)
    if sc_info is None or sc_info.num_lanes != _LANES or sc_info.num_subcores < _NUM_SUBCORES:
        return False
    if token_block <= 0 or num_tokens <= 0 or topk <= 0 or (token_block * topk) % _LANES != 0:
        return False
    if num_tokens * topk > (1 << _ROUTE_INDEX_BITS):
        return False
    if local_num_experts <= 0 or local_num_experts > _MAX_LOCAL_EXPERTS:
        return False
    if num_row_partitions <= 0:
        return False
    if e_tot is not None and (e_tot <= 0 or e_tot > 1024):
        return False
    return True


def build_r2_load_luts(
    f1_q_flat: jax.Array,
    my_rank: jax.Array,
    *,
    shifts: tuple[tuple[int, ...], ...],
    ep_size: int,
    n_prim: int,
    ep_num_replicas: int,
    owners_inv: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build 256-entry VMEM LUTs ``(lut_slot, lut_lo, lut_hi)`` for R=2 load mode.

    A route ``(t, e)`` with hash byte ``u256 in [0, 255]`` is owned by ``my_rank``
    iff ``lut_slot[e] >= 0`` and ``lut_lo[e] <= u256 < lut_hi[e]``:
      - primary slot (``k == 0``): ``lo = thresh_s, hi = 256`` (``u256 >= thresh_s``)
      - replica slot (``k == 1``): ``lo = 0, hi = thresh_s`` (``u256 < thresh_s``)
      - unowned expert: ``slot = -1, lo = 256, hi = 0`` (never kept).
    """
    e_tot = n_prim * ep_size
    local_e = n_prim * ep_num_replicas
    rank_i32 = my_rank.reshape(()).astype(jnp.int32)
    k_flat = jnp.asarray(
        [k for k in range(ep_num_replicas) for _ in range(n_prim)],
        dtype=jnp.int32,
    )
    if owners_inv is not None:
        g_s = jnp.asarray(owners_inv, dtype=jnp.int32)[rank_i32]
    else:
        shifts_flat = jnp.asarray(
            [shifts[k][j] for k in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        j_flat = jnp.asarray(
            [j for _ in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        g_s = ((rank_i32 + ep_size - shifts_flat) % ep_size) * n_prim + j_flat
    thresh_s = f1_q_flat.astype(jnp.int32)[g_s]
    slot_vals = jnp.arange(local_e, dtype=jnp.int32)
    lut_slot = jnp.full((e_tot,), -1, dtype=jnp.int32).at[g_s].set(slot_vals)
    lut_lo = (
        jnp.full((e_tot,), 256, dtype=jnp.int32)
        .at[g_s]
        .set(jnp.where(k_flat == jnp.int32(1), jnp.int32(0), thresh_s))
    )
    lut_hi = (
        jnp.full((e_tot,), 0, dtype=jnp.int32)
        .at[g_s]
        .set(jnp.where(k_flat == jnp.int32(1), thresh_s, jnp.int32(256)))
    )
    return lut_slot, lut_lo, lut_hi


def build_r2_load_luts_from_thresh(
    thresh_s: jax.Array,
    my_rank: jax.Array,
    *,
    shifts: tuple[tuple[int, ...], ...],
    ep_size: int,
    n_prim: int,
    ep_num_replicas: int,
    owners_inv: tuple[tuple[int, ...], ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build 256-entry VMEM LUTs ``(lut_slot, lut_lo, lut_hi)`` from per-slot ``thresh_s``."""
    e_tot = n_prim * ep_size
    local_e = n_prim * ep_num_replicas
    rank_i32 = my_rank.reshape(()).astype(jnp.int32)
    k_flat = jnp.asarray(
        [k for k in range(ep_num_replicas) for _ in range(n_prim)],
        dtype=jnp.int32,
    )
    if owners_inv is not None:
        g_s = jnp.asarray(owners_inv, dtype=jnp.int32)[rank_i32]
    else:
        shifts_flat = jnp.asarray(
            [shifts[k][j] for k in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        j_flat = jnp.asarray(
            [j for _ in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        g_s = ((rank_i32 + ep_size - shifts_flat) % ep_size) * n_prim + j_flat
    thresh_i32 = thresh_s.astype(jnp.int32)
    slot_vals = jnp.arange(local_e, dtype=jnp.int32)
    lut_slot = jnp.full((e_tot,), -1, dtype=jnp.int32).at[g_s].set(slot_vals)
    lut_lo = (
        jnp.full((e_tot,), 256, dtype=jnp.int32)
        .at[g_s]
        .set(jnp.where(k_flat == jnp.int32(1), jnp.int32(0), thresh_i32))
    )
    lut_hi = (
        jnp.full((e_tot,), 0, dtype=jnp.int32)
        .at[g_s]
        .set(jnp.where(k_flat == jnp.int32(1), thresh_i32, jnp.int32(256)))
    )
    return lut_slot, lut_lo, lut_hi


def build_halfcube_ep8_luts(
    my_rank: jax.Array,
    *,
    owners_inv: tuple[tuple[int, ...], ...],
    e_tot: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build 256-entry VMEM LUTs ``(lut_slot, lut_lo, lut_hi)`` for Half-Cube EP=8.

    Within each physical half-cube every global expert has exactly one owner
    rank (`R_eff = 1`), so every slot in ``owners_inv[my_rank]`` is owned
    unconditionally (`lut_lo = 0`, `lut_hi = 256`, zero diffusion/hash).
    """
    rank_i32 = my_rank.reshape(()).astype(jnp.int32)
    owners_inv_arr = jnp.asarray(owners_inv, dtype=jnp.int32)
    g_s = owners_inv_arr[rank_i32]
    local_e = int(owners_inv_arr.shape[1])
    slot_vals = jnp.arange(local_e, dtype=jnp.int32)
    lut_slot = jnp.full((e_tot,), -1, dtype=jnp.int32).at[g_s].set(slot_vals)
    lut_lo = jnp.full((e_tot,), 256, dtype=jnp.int32).at[g_s].set(jnp.int32(0))
    lut_hi = jnp.full((e_tot,), 0, dtype=jnp.int32).at[g_s].set(jnp.int32(256))
    return lut_slot, lut_lo, lut_hi


def build_r1_ep_luts(
    experts_start: jax.Array,
    *,
    e_tot: int,
    active_local_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build ``(lut_slot, lut_lo, lut_hi)`` for contiguous primary-only EP."""
    start_i32 = experts_start.reshape(()).astype(jnp.int32)
    local_ids = jnp.arange(e_tot, dtype=jnp.int32) - start_i32
    valid = (local_ids >= 0) & (local_ids < active_local_experts)
    lut_slot = jnp.where(valid, local_ids, jnp.int32(-1))
    lut_lo = jnp.zeros((e_tot,), dtype=jnp.int32)
    lut_hi = jnp.full((e_tot,), 256, dtype=jnp.int32)
    return lut_slot, lut_lo, lut_hi


def _sc_moe_route_compact_body(
    *args,
    num_blocks: int,
    block_size: int,
    chunks_per_block: int,
    topk: int,
    local_num_experts: int,
    e_pad: int,
    e_tot: int,
    use_lut: bool,
    use_r2_hash: bool,
    skip_zero_weights: bool,
    token_block: int = _TOKEN_BLOCK,
    emit_v3_sentinel: bool = True,
):
    if use_lut:
        (
            ids_hbm,
            w_hbm,
            lut_slot_hbm,
            lut_lo_hbm,
            lut_hi_hbm,
            out_gs_hbm,
            out_tok_hbm,
            out_meta_hbm,
            out_wt_hbm,
            out_rc_hbm,
            sh_hist,
            sh_cursor,
            ids_blk,
            w_blk,
            hist_loc,
            all_hist,
            all_cur,
            meta_blk,
            wt_blk,
            comp_tok,
            comp_pos,
            rc_blk,
            lut_slot_v,
            lut_lo_v,
            lut_hi_v,
            sem_ref,
        ) = args
    else:
        (
            ids_hbm,
            w_hbm,
            out_gs_hbm,
            out_tok_hbm,
            out_meta_hbm,
            out_wt_hbm,
            out_rc_hbm,
            sh_hist,
            sh_cursor,
            ids_blk,
            w_blk,
            hist_loc,
            all_hist,
            all_cur,
            meta_blk,
            wt_blk,
            comp_tok,
            comp_pos,
            rc_blk,
            sem_ref,
        ) = args

    sc_id = jax.lax.axis_index("subcore")
    # Disjoint explicit DMA semaphores per memory pair / concurrent stream:
    # Eliminates compiler fallback sflags where overlapping VMEM->HBM and
    # VMEM->VMEM_SHARED push streams on a shared fallback flag can deadlock
    # the TPU7x SGE.
    sem_in_ids = sem_ref.at[0]
    sem_in_w = sem_ref.at[1]
    sem_scat = sem_ref.at[2]
    sem_push_spmem = sem_ref.at[3]
    sem_push_hbm0 = sem_ref.at[4]
    sem_push_hbm1 = sem_ref.at[5]
    sem_push_hbm2 = sem_ref.at[6]

    b_start = (sc_id * num_blocks) // _NUM_SUBCORES
    b_end = ((sc_id + 1) * num_blocks) // _NUM_SUBCORES
    lane_iota = jnp.arange(_LANES, dtype=jnp.int32)

    if use_lut:
        pltpu.sync_copy(
            (lut_slot_hbm, lut_lo_hbm, lut_hi_hbm),
            (lut_slot_v, lut_lo_v, lut_hi_v),
        )

    def eval_chunk(b, v):
        idx_in_blk = v * _LANES + lane_iota
        dst_in_blk = idx_in_blk // topk
        tok_id = b * token_block + dst_in_blk
        chunk_off = pl.multiple_of(v * _LANES, _LANES)
        raw_id = ids_blk[pl.ds(chunk_off, _LANES)]
        w = w_blk[pl.ds(chunk_off, _LANES)]
        if use_lut:
            in_range = (raw_id >= 0) & (raw_id < e_tot)
            safe_raw = jnp.where(in_range, raw_id, jnp.int32(0))
            slot = plsc.load_gather(lut_slot_v, [safe_raw])
            valid = in_range & (slot >= 0)
            if skip_zero_weights:
                valid = valid & (w != jnp.float32(0.0))
            if use_r2_hash:
                # Exact uint32 bit-mix matching route_replicated_prefill_experts.
                t_u = tok_id.astype(jnp.uint32)
                e_u = safe_raw.astype(jnp.uint32)
                h = (t_u * jnp.uint32(0x9E3779B1)) ^ (e_u * jnp.uint32(0x85EBCA6B))
                h = h ^ (h >> jnp.uint32(16))
                h = h * jnp.uint32(0x7FEB352D)
                h = h ^ (h >> jnp.uint32(15))
                u256 = (h & jnp.uint32(255)).astype(jnp.int32)
                lo = plsc.load_gather(lut_lo_v, [safe_raw])
                hi = plsc.load_gather(lut_hi_v, [safe_raw])
                valid = valid & (u256 >= lo) & (u256 < hi)
            safe_e = jnp.where(valid, slot, jnp.int32(0))
        else:
            valid = (raw_id >= 0) & (raw_id < local_num_experts)
            if skip_zero_weights:
                valid = valid & (w != jnp.float32(0.0))
            safe_e = jnp.where(valid, raw_id, jnp.int32(0))
        return safe_e, valid, w, tok_id, dst_in_blk

    # Zero per-subcore local histogram in 16-lane chunks (required by
    # Mosaic-SC when needs_layout_passes=False).
    zero_i32 = jnp.zeros((_LANES,), dtype=jnp.int32)
    zero_f32 = jnp.zeros((_LANES,), dtype=jnp.float32)
    for ec in range(e_pad // _LANES):
        hist_loc[pl.ds(ec * _LANES, _LANES)] = zero_i32

    # PASS 1: Per-subcore expert histogram over owned 64-token blocks.
    def pass1_block(b, _):
        off = pl.multiple_of(b * block_size, _LANES)
        if skip_zero_weights:
            pltpu.sync_copy(
                (ids_hbm.at[pl.ds(off, block_size)], w_hbm.at[pl.ds(off, block_size)]),
                (ids_blk, w_blk),
            )
        else:
            pltpu.sync_copy(ids_hbm.at[pl.ds(off, block_size)], ids_blk)

        def p1_chunk(v):
            safe_e, valid, _, _, _ = eval_chunk(b, v)
            cnt_sc, last_mask = plsc.scan_count(safe_e, mask=valid)
            plsc.addupdate_scatter(hist_loc, [safe_e], cnt_sc, mask=last_mask)

        plsc.parallel_loop(0, chunks_per_block, unroll=4)(p1_chunk)
        return _

    jax.lax.fori_loop(b_start, b_end, pass1_block, jnp.int32(0))

    # Publish per-subcore histogram to VMEM_SHARED via explicit src_sem push stream.
    sh_off = pl.multiple_of(sc_id * e_pad, _LANES)
    pltpu.async_copy(
        hist_loc, sh_hist.at[pl.ds(sh_off, e_pad)], sem=None, src_sem=sem_push_spmem
    ).wait()
    plsc.subcore_barrier()

    # Deterministic global prefix sum on subcore 0 -> disjoint starting cursors.
    @pl.when(sc_id == 0)
    def _prefix():
        pltpu.sync_copy(sh_hist, all_hist)
        num_e_chunks = e_pad // _LANES
        running_expert_base = jnp.int32(0)
        for ec in range(num_e_chunks):
            tot_vec = jnp.zeros((_LANES,), dtype=jnp.int32)
            for s in range(_NUM_SUBCORES):
                tot_vec = tot_vec + all_hist[pl.ds(s * e_pad + ec * _LANES, _LANES)]
            hist_loc[pl.ds(ec * _LANES, _LANES)] = tot_vec
            inc = plsc.cumsum(tot_vec)
            exc = inc - tot_vec + running_expert_base
            running_expert_base = running_expert_base + jnp.sum(tot_vec)
            run_s = exc
            for s in range(_NUM_SUBCORES):
                all_cur[pl.ds(s * e_pad + ec * _LANES, _LANES)] = run_s
                run_s = run_s + all_hist[pl.ds(s * e_pad + ec * _LANES, _LANES)]

        # Step A: Push all_cur -> VMEM_SHARED and fully retire (wait_read +
        # sfence stream_spmem_retired) BEFORE issuing any VMEM -> HBM stream so
        # VMEM->VMEM_SHARED and VMEM->HBM push streams are never concurrently in flight.
        pltpu.async_copy(
            all_cur, sh_cursor, sem=None, src_sem=sem_push_spmem
        ).wait()

        # Step B: Zero only the strictly disjoint ragged_gather_v2 tail
        # [total_valid .. cdiv(total_valid, _GATHER_TAIL_ALIGN) * _GATHER_TAIL_ALIGN)
        # before Pass 2 begins (zero WAW DMA race vs Pass 2's [0..total_valid) scatter).
        total_valid = running_expert_base
        tail_end = (
            (total_valid + (_GATHER_TAIL_ALIGN - 1)) // _GATHER_TAIL_ALIGN
        ) * _GATHER_TAIL_ALIGN

        @pl.when(tail_end > total_valid)
        def _zero_gather_tail():
            comp_tok[pl.ds(0, _LANES)] = zero_i32
            aligned_start = ((total_valid + (_LANES - 1)) // _LANES) * _LANES

            @pl.when(aligned_start > total_valid)
            def _zero_partial_head():
                base = aligned_start - _LANES
                idxs = base + lane_iota
                comp_pos[pl.ds(0, _LANES)] = jnp.where(
                    idxs >= total_valid, idxs, jnp.int32(-1)
                )
                dz = pltpu.make_async_copy(
                    comp_tok.at[pl.ds(0, _LANES)],
                    out_tok_hbm.at[
                        plsc.Indices(
                            comp_pos.at[pl.ds(0, _LANES)], ignored_value=-1
                        )
                    ],
                    sem_scat,
                )
                dz.start()
                dz.wait()

            n_tail_chunks = (tail_end - aligned_start) // _LANES

            def _zero_tail_chunk(c, _acc):
                toff = pl.multiple_of(aligned_start + c * _LANES, _LANES)
                pltpu.async_copy(
                    comp_tok.at[pl.ds(0, _LANES)],
                    out_tok_hbm.at[pl.ds(toff, _LANES)],
                    sem=None,
                    src_sem=sem_push_hbm0,
                ).wait()
                return _acc

            jax.lax.fori_loop(0, n_tail_chunks, _zero_tail_chunk, jnp.int32(0))

        # Step C: Push hist_loc -> out_gs_hbm AFTER _zero_gather_tail so its
        # `sfence stream_hbm_retired` also retires `_zero_partial_head`'s `dz`
        # indirect HBM4B scatter before `subcore_barrier()` even when
        # n_tail_chunks == 0.
        pltpu.async_copy(
            hist_loc, out_gs_hbm, sem=None, src_sem=sem_push_hbm0
        ).wait()

    plsc.subcore_barrier()

    # Pull this subcore's deterministic starting cursor into hist_loc.
    pltpu.sync_copy(sh_cursor.at[pl.ds(sh_off, e_pad)], hist_loc)

    # PASS 2: Stable slot assignment, hardware stream compaction, and indirect
    # HBM4B scatter of only the valid token_indices_sorted entries.
    ev_idx_base = lane_iota & jnp.int32(~1)
    od_idx_base = ev_idx_base + jnp.int32(1)

    def pass2_block(b, _):
        off = pl.multiple_of(b * block_size, _LANES)
        # Overlap input HBM pulls with VMEM zeroing of output block buffers.
        di = pltpu.make_async_copy(
            ids_hbm.at[pl.ds(off, block_size)], ids_blk, sem_in_ids
        )
        dw = pltpu.make_async_copy(
            w_hbm.at[pl.ds(off, block_size)], w_blk, sem_in_w
        )
        di.start()
        dw.start()
        def _zero_blk(c, _acc):
            coff = pl.multiple_of(c * _LANES, _LANES)
            meta_blk[pl.ds(coff, _LANES)] = zero_i32
            wt_blk[pl.ds(coff, _LANES)] = zero_f32
            return _acc

        jax.lax.fori_loop(0, chunks_per_block + 1, _zero_blk, jnp.int32(0))
        di.wait()
        dw.wait()

        def p2_chunk(v, write_ptr):
            safe_e, valid, w, tok_id, dst_in_blk = eval_chunk(b, v)
            cnt_sc, last_mask = plsc.scan_count(safe_e, mask=valid)
            cur = plsc.load_gather(hist_loc, [safe_e], mask=valid)
            plsc.addupdate_scatter(hist_loc, [safe_e], cnt_sc, mask=last_mask)
            sorted_pos = cur + cnt_sc - jnp.int32(1)
            meta = jnp.bitwise_or(
                sorted_pos,
                jnp.left_shift(dst_in_blk, _ROUTE_INDEX_BITS),
            )
            plsc.store_compressed(meta_blk.at[pl.ds(write_ptr, _LANES)], meta, mask=valid)
            plsc.store_compressed(wt_blk.at[pl.ds(write_ptr, _LANES)], w, mask=valid)
            plsc.store_compressed(
                comp_tok.at[pl.ds(write_ptr, _LANES)], tok_id, mask=valid
            )
            plsc.store_compressed(
                comp_pos.at[pl.ds(write_ptr, _LANES)], sorted_pos, mask=valid
            )
            return write_ptr + plsc.all_reduce_population_count(valid)[0]

        # Sequential scf.for (NOT plsc.parallel_loop!) so LLVM preserves the
        # cross-iteration RAW memory backedge on hist_loc (load_gather ->
        # addupdate_scatter) and on store_compressed.
        count = jax.lax.fori_loop(0, chunks_per_block, p2_chunk, jnp.int32(0))

        # Indirect HBM4B scatter of compacted valid (tok_id -> sorted_pos) pairs.
        n_chunks = (count + (_LANES - 1)) // _LANES

        @pl.when(count > 0)
        def _scatter_toks():
            last_start = pl.multiple_of((n_chunks - 1) * _LANES, _LANES)
            keep_tail = (last_start + lane_iota) < count
            comp_pos[pl.ds(last_start, _LANES)] = jnp.where(
                keep_tail, comp_pos[pl.ds(last_start, _LANES)], jnp.int32(-1)
            )

            def sc_loop(c, _acc):
                coff = pl.multiple_of(c * _LANES, _LANES)
                dsc = pltpu.make_async_copy(
                    comp_tok.at[pl.ds(coff, _LANES)],
                    out_tok_hbm.at[
                        plsc.Indices(
                            comp_pos.at[pl.ds(coff, _LANES)], ignored_value=-1
                        )
                    ],
                    sem_scat,
                )
                dsc.start()
                dsc.wait()
                return _acc

            jax.lax.fori_loop(0, n_chunks, sc_loop, jnp.int32(0))

        if emit_v3_sentinel and token_block == _TOKEN_BLOCK and topk >= 2:
            # Exact fixed_two_route_blocks sentinel rule matching ragged_gather_reduce_v3.
            def _check_128(_op):
                all_paired = jnp.bool_(True)
                for c in range(2 * _TOKEN_BLOCK // _LANES):
                    base = c * _LANES
                    d_ev = jnp.bitwise_right_shift(
                        plsc.load_gather(meta_blk, [base + ev_idx_base]),
                        _ROUTE_INDEX_BITS,
                    )
                    d_od = jnp.bitwise_right_shift(
                        plsc.load_gather(meta_blk, [base + od_idx_base]),
                        _ROUTE_INDEX_BITS,
                    )
                    all_paired = all_paired & jnp.all(d_ev == d_od)
                return jnp.where(all_paired, jnp.int32(128), jnp.int32(129))

            final_count = jax.lax.cond(
                count == (2 * _TOKEN_BLOCK),
                _check_128,
                lambda _: count,
                operand=None,
            )
        else:
            # Non-v3 token_block or topk < 2 does not use the v3
            # fixed_two_route fast path, so exact count needs no sentinel bump.
            final_count = count
        rc_blk[...] = jnp.full((_TOKEN_SUBCHUNK,), final_count, dtype=jnp.int32)

        rc_off = pl.multiple_of(b * _TOKEN_SUBCHUNK, _TOKEN_SUBCHUNK)
        dm = pltpu.async_copy(
            meta_blk.at[pl.ds(0, block_size)],
            out_meta_hbm.at[pl.ds(off, block_size)],
            sem=None,
            src_sem=sem_push_hbm0,
        )
        dw_o = pltpu.async_copy(
            wt_blk.at[pl.ds(0, block_size)],
            out_wt_hbm.at[pl.ds(off, block_size)],
            sem=None,
            src_sem=sem_push_hbm1,
        )
        drc = pltpu.async_copy(
            rc_blk,
            out_rc_hbm.at[pl.ds(rc_off, _TOKEN_SUBCHUNK)],
            sem=None,
            src_sem=sem_push_hbm2,
        )
        dm.wait()
        dw_o.wait()
        drc.wait()
        return _

    jax.lax.fori_loop(b_start, b_end, pass2_block, jnp.int32(0))


def sc_moe_route_and_compact(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    local_num_experts: int,
    num_row_partitions: int,
    lut_slot: jax.Array | None = None,
    lut_lo: jax.Array | None = None,
    lut_hi: jax.Array | None = None,
    e_tot: int = 256,
    skip_zero_weights: bool = True,
    use_r2_hash: bool = False,
    token_block: int = _TOKEN_BLOCK,
    emit_v3_sentinel: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused SparseCore MoE routing, permute-index build, and route compaction.

    Returns ``(group_sizes, token_indices_sorted, route_metadata, route_weights,
    route_counts)`` directly consumable by ``ragged_gather_v2``, ``gmm_v2``, and
    ``ragged_gather_reduce_v3`` / ``ragged_gather_reduce_v4``.
    """
    num_tokens, topk = topk_ids.shape
    block_size = token_block * topk
    if block_size % _LANES != 0:
        raise ValueError(f"{token_block} * topk ({block_size}) must be divisible by {_LANES}")
    chunks_per_block = block_size // _LANES
    token_alignment = num_row_partitions * token_block
    padded_num_tokens = _align_to(num_tokens, token_alignment)
    num_blocks = padded_num_tokens // token_block
    e_pad = _align_to(local_num_experts, _LANES)
    use_lut = lut_slot is not None

    ids_2d = topk_ids.astype(jnp.int32)
    w_2d = topk_weights.astype(jnp.float32)
    if padded_num_tokens > num_tokens:
        pad_t = padded_num_tokens - num_tokens
        ids_2d = jnp.pad(ids_2d, ((0, pad_t), (0, 0)), constant_values=-1)
        w_2d = jnp.pad(w_2d, ((0, pad_t), (0, 0)), constant_values=0.0)
    ids_flat = ids_2d.reshape(num_blocks * block_size)
    w_flat = w_2d.reshape(num_blocks * block_size)

    if use_lut:
        assert lut_lo is not None and lut_hi is not None
        e_lut = _align_to(e_tot, _LANES)
        lut_slot_i = lut_slot.astype(jnp.int32)
        lut_lo_i = lut_lo.astype(jnp.int32)
        lut_hi_i = lut_hi.astype(jnp.int32)
        if lut_slot_i.shape[0] < e_lut:
            pad_e = e_lut - lut_slot_i.shape[0]
            lut_slot_i = jnp.pad(lut_slot_i, (0, pad_e), constant_values=-1)
            lut_lo_i = jnp.pad(lut_lo_i, (0, pad_e), constant_values=256)
            lut_hi_i = jnp.pad(lut_hi_i, (0, pad_e), constant_values=0)

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=_NUM_SUBCORES,
    )
    scratch: list = [
        pltpu.VMEM_SHARED((_NUM_SUBCORES * e_pad,), jnp.int32),
        pltpu.VMEM_SHARED((_NUM_SUBCORES * e_pad,), jnp.int32),
        pltpu.VMEM((block_size,), jnp.int32),
        pltpu.VMEM((block_size,), jnp.float32),
        pltpu.VMEM((e_pad,), jnp.int32),
        pltpu.VMEM((_NUM_SUBCORES * e_pad,), jnp.int32),
        pltpu.VMEM((_NUM_SUBCORES * e_pad,), jnp.int32),
        pltpu.VMEM((block_size + _LANES,), jnp.int32),
        pltpu.VMEM((block_size + _LANES,), jnp.float32),
        pltpu.VMEM((block_size + _LANES,), jnp.int32),
        pltpu.VMEM((block_size + _LANES,), jnp.int32),
        pltpu.VMEM((_TOKEN_SUBCHUNK,), jnp.int32),
    ]
    if use_lut:
        scratch.extend(
            [
                pltpu.VMEM((e_lut,), jnp.int32),
                pltpu.VMEM((e_lut,), jnp.int32),
                pltpu.VMEM((e_lut,), jnp.int32),
            ]
        )
    # 7 disjoint DMA semaphores (SC tile has 64 hardware sflags):
    # [0]=in_ids, [1]=in_w, [2]=scat, [3]=push_spmem, [4..6]=push_hbm0..2.
    scratch.append(pltpu.SemaphoreType.DMA((7,)))

    out_tok_len = _align_to(num_tokens * topk, _GATHER_TAIL_ALIGN)
    out_types = (
        jax.ShapeDtypeStruct((e_pad,), jnp.int32),
        jax.ShapeDtypeStruct((out_tok_len,), jnp.int32),
        jax.ShapeDtypeStruct((num_blocks * block_size,), jnp.int32),
        jax.ShapeDtypeStruct((num_blocks * block_size,), jnp.float32),
        jax.ShapeDtypeStruct((num_blocks * _TOKEN_SUBCHUNK,), jnp.int32),
    )
    body = functools.partial(
        _sc_moe_route_compact_body,
        num_blocks=num_blocks,
        block_size=block_size,
        chunks_per_block=chunks_per_block,
        topk=topk,
        local_num_experts=local_num_experts,
        e_pad=e_pad,
        e_tot=e_tot,
        use_lut=use_lut,
        use_r2_hash=use_r2_hash,
        skip_zero_weights=skip_zero_weights,
        token_block=token_block,
        emit_v3_sentinel=emit_v3_sentinel,
    )
    tb_suffix = "" if token_block == _TOKEN_BLOCK else f"_tb{token_block}"
    kernel_fn = core_map_helper.kernel(
        body,
        out_type=out_types,
        mesh=mesh,
        scratch_types=tuple(scratch),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        name=f"sc_moe_route_compact_v2_e{local_num_experts}_nrp{num_row_partitions}{tb_suffix}",
    )
    if use_lut:
        gs, tok, rm, rw, rc = kernel_fn(ids_flat, w_flat, lut_slot_i, lut_lo_i, lut_hi_i)
    else:
        gs, tok, rm, rw, rc = kernel_fn(ids_flat, w_flat)
    tok_out = tok if out_tok_len == num_tokens * topk else tok[: num_tokens * topk]
    return gs[:local_num_experts], tok_out, rm, rw, rc

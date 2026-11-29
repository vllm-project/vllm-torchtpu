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
"""Exact unsorted top-k over fp32 score rows on SparseCore.

Single-stage multi-subcore selection with VMEM_SHARED global histogram:
1. For any batch size B (including B = 1, 2, 4, 8, 16, 32) and N in 2048..256K,
   rows are partitioned into P slices across up to 16 subcores per SparseCore.
2. When P == 1, all 32 subcores independently find the top-k on their full row
   in lock-free, single-subcore mode.
3. When P > 1, groups of P subcores on the same SparseCore cooperatively build
   and refine a global radix histogram in ``VMEM_SHARED`` to find the exact
   global threshold and emit only the final k winners directly to HBM in a
   single stage.

Output rows are the top-k column indices in unspecified order, ``-1``
suffix-padded, matching an exact top-k over the given scores as a set (equal
boundary scores may be broken differently). ``-inf`` scores and positions at
or beyond ``row_lengths`` are never selected. NaNs are unsupported.
"""

import dataclasses
import functools
import math
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from .tpu_info import tpu_info as _tpu_info

LANES = 16
NUM_BUCKETS = 256
# Largest per-subcore resident slice, in 32-bit words (128KB; double-buffered by
# emit_pipeline to 256KB out of the 512KB tile memory). Rows that would need more
# than 16 slices use slices of up to twice this, single-buffered instead.
MAX_SLICE_WORDS = 32 * 1024
# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8
# Bounded copy (one subcore per row, two row buffers, plus the prefilter's candidate
# buffer): the words they may take (384KB of the 512KB tile memory), and the words per
# score DMA (large, small).
BOUNDED_MAX_WORDS = 96 * 1024
BOUNDED_CHUNK_WORDS = (8192, 1024)
# q38jax prefilter: rows of at least this many 16-lane vectors are compacted first.
PREFILTER_MIN_CHUNKS = 512

L0_SHIFT = 24
REFINE_LEVELS, REFINE_BITS = 3, 8  # shifts 16, 8, 0 below L0_SHIFT, 8-bit buckets
MONO_MASK = 0x7FFFFFFF
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))


def _cdiv(a, b):
    return (a + b - 1) // b


def _align_to(x, a):
    return _cdiv(x, a) * a


def _cdiv_dyn(x):
    return jnp.right_shift(x + (LANES - 1), 4)


@dataclasses.dataclass(frozen=True)
class _RowRef:
    """A score row at word offset base (static or traced) of a VMEM ref."""

    ref: Any
    base: Any = 0

    def load(self, off: Any) -> jax.Array:
        return self.ref[pl.ds(self.base + off, LANES)]

    def store(self, off: Any, v: jax.Array) -> None:
        self.ref[pl.ds(self.base + off, LANES)] = v

    def gather(self, idx: jax.Array) -> jax.Array:
        return plsc.load_gather(self.ref, (idx + self.base,))


def _topk_body(
    scores_hbm,  # i32[padded_b * p * slice_len] (fp32 score bits)
    lengths_hbm,  # i32[padded_b * p * LANES]
    out_hbm,  # i32[padded_b * k]
    keys_hbm,  # i32[padded_b * k] | None
    glob_vmem,
    rowbuf_vmem,
    keybuf_vmem,
    peer_hist_vmem,
    peer_idx_vmem,
    peer_key_vmem,
    shared_hist_vmem,
    shared_counts_vmem,
    shared_idx_vmem,
    shared_key_vmem,
    cand_idx_vmem=None,
    bounded_rows=None,  # i32[2 * slice_len]: two row slots
    # i32[num_waves * LANES], i32[LANES]: own rows' lengths, the current one
    bounded_lens=None,
    bounded_out=None,  # i32[4 * k]: (slot, idx | keys) output rows
    bounded_sems=None,  # DMA (row slots, out slots, lengths)
    *,
    b: int,
    n: int,
    k: int,
    p: int = 1,
    slice_len: int,
    num_waves: int,
    write_empty: bool,
    return_scores: bool,
    local_idxs_hbm: Any = None,
    bounded_copy: bool = False,
    prefilter: bool = False,
    floors: bool = False,
):
    dcp_merge = local_idxs_hbm is not None
    num_subcores = 16
    num_sc_cores = 2
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * num_subcores + sub

    groups_per_core = num_subcores // p
    groups_per_chip = num_sc_cores * groups_per_core
    if p == num_subcores:
        group_id = jnp.int32(0)
        s = sub
        group_base = jnp.int32(0)
    else:
        group_id = jnp.right_shift(sub, int(np.log2(p)))
        s = jnp.bitwise_and(sub, jnp.int32(p - 1))
        group_base = group_id * p
    col_base = s * slice_len

    lane_iota = jnp.arange(LANES, dtype=jnp.int32)
    neg_inf_key = jnp.int32(KEY_NEG_INF)

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def monotone_key(bits):
        m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
        return jnp.bitwise_xor(bits, m)

    # p == 1: key 0 (score +0.0, common under relu scoring) is its own L0 bucket, so a
    # k-th score of exactly 0 is found without the three refinement walks. Windows of
    # prefix 0 above shift 0 then hold only positive keys.
    zero_split = p == 1
    l0_chunks = (NUM_BUCKETS + LANES) // LANES if zero_split else NUM_BUCKETS // LANES

    def key_window(prefix, shift):
        """Scalar bounds of the key range ``key >> shift == prefix``."""
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        lo_excl = jnp.maximum(lo, neg_inf_key + 1) - 1
        if zero_split:
            lo_excl = jnp.where((prefix == 0) & (shift > 0), 0, lo_excl)
        return lo_excl, jnp.maximum(hi, neg_inf_key)

    def zero_hist(bound):
        def body(i):
            glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, bound, unroll=8)(body)

    def hist_add(bucket, mask):
        """Accumulates one chunk's bucket counts into the histogram."""
        dup, last = plsc.scan_count(bucket, mask=mask)
        plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)

    def sync_and_reduce_hist(slot: int, active_hist):
        """Syncs per-subcore histograms via VMEM_SHARED, reducing across P slices."""
        if p == 1:
            return

        @pl.when(active_hist)
        def _():
            dst_off = pl.multiple_of((slot * num_subcores + sub) * NUM_BUCKETS, LANES)
            pltpu.sync_copy(
                glob_vmem.at[pl.ds(0, NUM_BUCKETS)],
                shared_hist_vmem.at[pl.ds(dst_off, NUM_BUCKETS)],
            )

        plsc.subcore_barrier()

        @pl.when(active_hist)
        def _():
            src_off = pl.multiple_of(
                (slot * num_subcores + group_base) * NUM_BUCKETS, LANES
            )
            pltpu.sync_copy(
                shared_hist_vmem.at[pl.ds(src_off, p * NUM_BUCKETS)],
                peer_hist_vmem.at[pl.ds(0, p * NUM_BUCKETS)],
            )

            def init_hist(i):
                glob_vmem[pl.ds(i * LANES, LANES)] = peer_hist_vmem[
                    pl.ds(i * LANES, LANES)
                ]

            plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(init_hist)

            def add_peer(t):
                def add_chunk(i):
                    glob_vmem[pl.ds(i * LANES, LANES)] = (
                        glob_vmem[pl.ds(i * LANES, LANES)]
                        + peer_hist_vmem[pl.ds(t * NUM_BUCKETS + i * LANES, LANES)]
                    )

                plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(add_chunk)

            plsc.parallel_loop(1, p, unroll=1)(add_peer)

    def scan_glob(bound):
        def body(i, carry):
            c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + carry
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            return c[LANES - 1]

        return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(
            body
        )  # pytype: disable=bad-argument-type

    def find_bucket(bound, thresh):
        def body(i, cnt):
            below = glob_vmem[pl.ds(i * LANES, LANES)] <= thresh
            return cnt + plsc.all_reduce_population_count(below)[0]

        return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(
            body
        )  # pytype: disable=bad-argument-type

    def class_floor(scores_vmem: _RowRef, nacc, nblk, int_min):
        """L = min over the k column classes of the class max, and whether several
        classes top out at exactly L."""

        # Raw bits: a class holding a key >= 0 has its true max; a min below 0 (a class
        # without nonnegative scores) disables the filter.
        def blk(r, accs):
            return tuple(
                jnp.maximum(a, scores_vmem.load((r * nacc + j) * LANES))
                for j, a in enumerate(accs)
            )

        accs = plsc.parallel_loop(
            0,
            nblk,
            unroll=1,
            carry=tuple(jnp.full((LANES,), int_min, jnp.int32) for _ in range(nacc)),
        )(blk)  # pytype: disable=bad-argument-type
        m = accs[0]
        for a in accs[1:]:
            m = jnp.minimum(m, a)
        glob_vmem[pl.ds(0, LANES)] = m
        lim = vec_at(glob_vmem, 0)
        for lane in range(1, LANES):
            lim = jnp.minimum(lim, glob_vmem[pl.ds(lane, LANES)][0])
        # Bits >= 0 order as keys and every negative-float bit pattern is below lim >=
        # 0.
        lim = jnp.where(lim >= 0, lim, int_min)
        eq_classes = jnp.zeros((LANES,), jnp.int32)
        for a in accs:
            eq_classes = eq_classes + (a == lim).astype(jnp.int32)
        return lim, plsc.cumsum(eq_classes)[LANES - 1] > 1

    def _prefilter(scores_vmem: _RowRef, len_slice_vmem, i_hi, walk_chunks, use):
        """q38jax: compacts the row in place to the keys that can win, original columns
        in cand_idx_vmem; returns the candidate count. L = min over the k column classes
        (column % k) of the class max, so >= k keys are >= L: keep keys > L and the
        first k keys == L (ties go to lower columns). Same winners, in the same column
        order. floors: L and the tie hint come precomputed in lanes 1 and 2 of the row's
        lengths vector (row_floors)."""
        assert cand_idx_vmem is not None
        # Rows under PREFILTER_MIN_CHUNKS vectors skip it (its fixed per-row cost
        # dominates).
        glob_vmem[pl.ds(3 * LANES, LANES)] = jnp.full((LANES,), i_hi, jnp.int32)

        @pl.when(use)
        def _():
            nacc = k // LANES
            nblk = (walk_chunks + nacc - 1) // nacc
            int_min = jnp.int32(np.iinfo(np.int32).min)

            @pl.when(i_hi > 0)
            def _():
                tail = (walk_chunks - 1) * LANES
                scores_vmem.store(
                    tail,
                    jnp.where(
                        tail + lane_iota < i_hi,
                        scores_vmem.load(tail),
                        jnp.int32(BITS_NEG_INF),
                    ),
                )

            def pad(i):  # whole k-column blocks for the class maxima
                scores_vmem.store(i * LANES, jnp.full((LANES,), int_min, jnp.int32))

            plsc.parallel_loop(walk_chunks, nblk * nacc, unroll=1)(pad)

            if floors:
                hint = len_slice_vmem[pl.ds(0, LANES)]
                lim, ties_first = hint[1], hint[2] != 0
            else:
                lim, ties_first = class_floor(scores_vmem, nacc, nblk, int_min)

            def compact(col_cap):
                # Columns below col_cap (whole vectors) keep keys >= L, the rest keys >
                # L: two loops, each with a loop-invariant threshold.
                def run(lo, hi, thr, woff):
                    def comp(i, woff):
                        keep = scores_vmem.load(i * LANES) >= thr
                        plsc.store_compressed(
                            cand_idx_vmem.at[pl.ds(woff, LANES)],
                            i * LANES + lane_iota,
                            mask=keep,
                        )
                        return woff + plsc.all_reduce_population_count(keep)[0]

                    return plsc.parallel_loop(lo, hi, unroll=8, carry=woff)(
                        comp
                    )  # pytype: disable=bad-argument-type

                split = jnp.minimum(col_cap // LANES, walk_chunks)
                return run(
                    split, walk_chunks, lim + 1, run(0, split, lim, jnp.int32(0))
                )

            # Ties at L go to lower columns: keep the ties below the SCAN_UNROLL-vector
            # block holding the k-th one. Blocks past walk_chunks hold padding
            # (int_min), which ties only lim == int_min, after every real column.
            big = jnp.int32(np.iinfo(np.int32).max)
            tie_blocks = (walk_chunks + SCAN_UNROLL - 1) // SCAN_UNROLL

            def tie_blk(r, carry):
                total, cap = carry
                acc = jnp.zeros((LANES,), jnp.int32)
                for u in range(SCAN_UNROLL):
                    row = scores_vmem.load((r * SCAN_UNROLL + u) * LANES)
                    acc = acc + (row == lim).astype(jnp.int32)
                total = total + plsc.cumsum(acc)[LANES - 1]
                cap = jnp.where(
                    (cap == big) & (total >= k), (r + 1) * SCAN_UNROLL * LANES, cap
                )
                return total, cap

            def tie_cap():
                # Ties usually sit early (prior context scoring 0): a short prefix
                # first.
                head = jnp.minimum(tie_blocks, 8)
                total, cap = plsc.parallel_loop(0, head, carry=(jnp.int32(0), big))(
                    tie_blk
                )  # pytype: disable=bad-argument-type
                return plsc.parallel_loop(
                    head, jnp.where(cap == big, tie_blocks, head), carry=(total, cap)
                )(tie_blk)[1]  # pytype: disable=bad-argument-type

            def put(slot, x):  # a scalar out of a pl.when branch, through glob_vmem
                glob_vmem[pl.ds(slot * LANES, LANES)] = jnp.full((LANES,), x, jnp.int32)

            # Many classes topping out at exactly L (all-zero prior context) predict a
            # tie at the k-th key: find the tie cap first and compact once. Otherwise
            # compact the keys above L, and only under k of them add the ties in a
            # second pass.
            # Pass 1 runs only when pass 0 compacted without the cap and found under k
            # keys; one copy of each loop (code size).
            put(1, 0)

            def attempt(t, carry):
                short = jnp.logical_not(ties_first) & (vec_at(glob_vmem, 2 * LANES) < k)

                @pl.when((t == 0) | short)
                def _():
                    @pl.when((t > 0) | ties_first)
                    def _():
                        put(1, tie_cap())

                    put(2, compact(vec_at(glob_vmem, LANES)))

                return carry

            lax.fori_loop(0, 2, attempt, 0)

            cnt = vec_at(glob_vmem, 2 * LANES)

            # Candidate keys to the row's front, in place: a slot's column is >= the
            # slot, so a block's gathers all read before its stores and no later block's
            # key is overwritten.
            def gather(j, carry):
                keys = []
                for u in range(SCAN_UNROLL):
                    v = j * SCAN_UNROLL + u
                    ok = v * LANES + lane_iota < cnt
                    idx = jnp.where(ok, cand_idx_vmem[pl.ds(v * LANES, LANES)], 0)
                    keys.append(scores_vmem.gather(idx))
                for u, key in enumerate(keys):
                    scores_vmem.store((j * SCAN_UNROLL + u) * LANES, key)
                return carry

            lax.fori_loop(
                0, (_cdiv_dyn(cnt) + SCAN_UNROLL - 1) // SCAN_UNROLL, gather, 0
            )
            glob_vmem[pl.ds(3 * LANES, LANES)] = jnp.full((LANES,), cnt, jnp.int32)

        return vec_at(glob_vmem, 3 * LANES)

    def _run_step(
        scores_vmem: _RowRef,
        len_slice_vmem,
        out_vmem: Any = None,
        keys_vmem: Any = None,
        local_idxs_vmem: Any = None,
        wave: Any = None,
    ):
        w = pl.program_id(0) if wave is None else wave
        row = (
            w * (num_sc_cores * num_subcores) + flat
            if p == 1
            else w * groups_per_chip + core * groups_per_core + group_id
        )
        active = row < b
        row_eff_len = (
            jnp.int32(n) if dcp_merge else jnp.minimum(vec_at(len_slice_vmem, 0), n)
        )
        row_eff_len = jnp.where(active, row_eff_len, 0)

        if p == 1:
            i_hi = jnp.where(row_eff_len > 0, jnp.minimum(slice_len, row_eff_len), 0)
        else:
            i_hi = jnp.clip(row_eff_len - col_base, 0, slice_len)
        walk_chunks = _cdiv_dyn(i_hi)
        use_pf = walk_chunks >= PREFILTER_MIN_CHUNKS
        if prefilter:
            i_hi = _prefilter(scores_vmem, len_slice_vmem, i_hi, walk_chunks, use_pf)
            walk_chunks = _cdiv_dyn(i_hi)

        zero_hist(l0_chunks)

        @pl.when(i_hi > 0)
        def _():
            tail = (walk_chunks - 1) * LANES
            scores_vmem.store(
                tail,
                jnp.where(
                    tail + lane_iota < i_hi,
                    scores_vmem.load(tail),
                    jnp.int32(BITS_NEG_INF),
                ),
            )

            def hist0_body(i):
                key = monotone_key(scores_vmem.load(i * LANES))
                scores_vmem.store(i * LANES, key)
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                if zero_split:
                    bucket = bucket + jnp.where(key > 0, 1, 0)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

        sync_and_reduce_hist(0, active)

        total = scan_glob(l0_chunks)
        keep_all = total <= k

        b_star = find_bucket(l0_chunks, total - k)
        cum_at = vec_at(glob_vmem, b_star)
        cum_lo = jnp.where(b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0)
        c_hi = total - cum_at
        cnt = cum_at - cum_lo
        quota = k - c_hi

        prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
        shift = jnp.int32(L0_SHIFT)
        done = keep_all | (quota == cnt)
        if zero_split:
            is_zero = b_star == NUM_BUCKETS // 2
            prefix = jnp.where(b_star > NUM_BUCKETS // 2, prefix - 1, prefix)
            shift = jnp.where(is_zero, 0, shift)
            done = done | is_zero

        # One loop over the refinement levels (not unrolled: the SparseCore's code size
        # costs).
        def refine(lvl_idx, carry):
            prefix, shift, quota, cnt, done = carry
            lvl_shift = L0_SHIFT - REFINE_BITS * lvl_idx
            hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
            zero_hist(hist_bound)
            active_walk = jnp.where(done, 0, walk_chunks)
            lo_excl, hi_incl = key_window(prefix, shift)

            def ref_body(i):
                key = scores_vmem.load(i * LANES)
                match = (key > lo_excl) & (key <= hi_incl)
                bucket = jnp.bitwise_and(
                    jnp.right_shift(key, lvl_shift), jnp.int32(NUM_BUCKETS - 1)
                )
                hist_add(bucket, match)

            plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)

            sync_and_reduce_hist(jnp.bitwise_and(lvl_idx, 1), ~done)

            sub_total = scan_glob(hist_bound)
            b2 = find_bucket(hist_bound, sub_total - quota)
            cum_at2 = vec_at(glob_vmem, b2)
            cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
            c_above2 = sub_total - cum_at2
            cnt2 = cum_at2 - cum_lo2
            quota2 = quota - c_above2

            new_prefix = jnp.left_shift(prefix, shift - lvl_shift) | b2
            new_done = done | (quota2 == cnt2) | (quota2 == 0)
            return (
                jnp.where(done, prefix, new_prefix),
                jnp.where(done, shift, lvl_shift),
                jnp.where(done, quota, quota2),
                jnp.where(done, cnt, cnt2),
                new_done,
            )

        prefix, shift, quota, cnt, done = lax.fori_loop(
            1,
            REFINE_LEVELS + 1,
            refine,
            (prefix, jnp.int32(shift), quota, cnt, done),
        )

        def fill_body(i):
            rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
            if return_scores:
                keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
                    (LANES,), BITS_NEG_INF, jnp.int32
                )

        if p == 1:
            fill_bound = (
                k // LANES if dcp_merge else jnp.where(total < k, k // LANES, 0)
            )
        else:
            fill_bound = jnp.where((s == 0) & (total < k), k // LANES, 0)
        plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

        lo_excl, hi_incl = key_window(prefix, shift)
        if p == 1:
            my_take = jnp.where(keep_all, 0, quota)
            take_all_ties = keep_all | (my_take >= cnt)
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)
        else:
            last_b = jnp.bitwise_and(prefix, jnp.int32(0xFF))

            def tie_body(t, carry):
                tb, cs = carry
                c_t = vec_at(peer_hist_vmem, t * NUM_BUCKETS + last_b)
                return (
                    jnp.where(t < s, tb + c_t, tb),
                    jnp.where(t == s, c_t, cs),
                )

            ties_before, cnt_s = plsc.parallel_loop(
                0, p, unroll=1, carry=(jnp.int32(0), jnp.int32(0))
            )(tie_body)

            global_take_all = keep_all | (quota >= cnt)
            global_drop_all = (~keep_all) & (quota <= 0)
            my_take = jnp.where(
                global_take_all,
                cnt_s,
                jnp.where(
                    global_drop_all,
                    0,
                    jnp.clip(quota - ties_before, 0, cnt_s),
                ),
            )
            take_all_ties = global_take_all | ((my_take >= cnt_s) & (cnt_s > 0))
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)

        if dcp_merge:
            score_chunk_base = vec_at(len_slice_vmem, 0) * (k // LANES)
            emit_chunks = jnp.where(active, k // LANES, 0)

            def count_prior_ties(i, rank):
                key = scores_vmem.load(i * LANES)
                in_set = (key > lo_excl) & (key <= hi_incl)
                return rank + plsc.all_reduce_population_count(in_set)[0]

            prior_ties = plsc.parallel_loop(
                0,
                jnp.where((~whole_bucket) & active, score_chunk_base, 0),
                unroll=4,
                carry=jnp.int32(0),
                # pyrefly: ignore[bad-argument-type]
            )(count_prior_ties)
        else:
            score_chunk_base = 0
            emit_chunks = jnp.where(active, walk_chunks, 0)
            prior_ties = jnp.int32(0)

        def emit(i, woff, key, sel):
            if dcp_merge:
                col_offset = local_idxs_vmem[pl.ds(i * LANES, LANES)]
                sel = sel & (col_offset >= 0)
            elif prefilter:
                assert cand_idx_vmem is not None
                col_offset = jnp.where(
                    use_pf,
                    cand_idx_vmem[pl.ds(i * LANES, LANES)],
                    i * LANES + lane_iota,
                )
            else:
                col_offset = (
                    i * LANES + lane_iota
                    if p == 1
                    else col_base + i * LANES + lane_iota
                )
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(woff, LANES)],
                col_offset,
                mask=sel,
            )
            if return_scores:
                plsc.store_compressed(
                    keybuf_vmem.at[pl.ds(woff, LANES)],
                    monotone_key(key),
                    mask=sel,
                )
            return woff + plsc.all_reduce_population_count(sel)[0]

        def emit_whole(i, woff):
            key = scores_vmem.load((score_chunk_base + i) * LANES)
            return emit(i, woff, key, key > gate)

        m_whole = plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, emit_chunks, 0),
            unroll=SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit_whole)  # pytype: disable=bad-argument-type

        def emit_ranked(i, carry):
            woff, rank = carry
            key = scores_vmem.load((score_chunk_base + i) * LANES)
            in_set = key > lo_excl
            strict = key > hi_incl
            tie_rank = (
                plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32)) + rank
            )
            sel = strict | (in_set & (tie_rank <= my_take))
            return emit(i, woff, key, sel), tie_rank[LANES - 1]

        m_ranked, _ = plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, 0, emit_chunks),
            unroll=4,
            carry=(jnp.int32(0), prior_ties),
        )(emit_ranked)

        if p == 1:

            def copy_out(i):
                out_vmem[pl.ds(i * LANES, LANES)] = rowbuf_vmem[pl.ds(i * LANES, LANES)]
                if return_scores:
                    keys_vmem[pl.ds(i * LANES, LANES)] = keybuf_vmem[
                        pl.ds(i * LANES, LANES)
                    ]

            plsc.parallel_loop(0, k // LANES, unroll=4)(copy_out)
        else:
            # pyrefly: ignore[bad-argument-type]
            m_s = jnp.where(whole_bucket, m_whole, m_ranked)
            w_slot = jnp.bitwise_and(w, jnp.int32(1))
            glob_vmem[pl.ds(0, LANES)] = jnp.broadcast_to(m_s, (LANES,))

            @pl.when(active)
            def _():
                cnt_off = pl.multiple_of((w_slot * num_subcores + sub) * LANES, LANES)
                pltpu.sync_copy(
                    glob_vmem.at[pl.ds(0, LANES)],
                    shared_counts_vmem.at[pl.ds(cnt_off, LANES)],
                )

            chunks_s = _cdiv_dyn(m_s)
            aligned_m_s = pl.multiple_of(chunks_s * LANES, LANES)

            @pl.when(active & (s > 0) & (chunks_s > 0))
            def _():
                base_off = pl.multiple_of((w_slot * num_subcores + sub) * k, LANES)
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, aligned_m_s)],
                    shared_idx_vmem.at[pl.ds(base_off, aligned_m_s)],
                )
                if return_scores:
                    pltpu.sync_copy(
                        keybuf_vmem.at[pl.ds(0, aligned_m_s)],
                        shared_key_vmem.at[pl.ds(base_off, aligned_m_s)],
                    )

            plsc.subcore_barrier()

            should_write = active & (jnp.bool_(write_empty) | (row_eff_len > 0))

            @pl.when((s == 0) & should_write)
            def _():
                grp_cnt_off = pl.multiple_of(
                    (w_slot * num_subcores + group_base) * LANES, LANES
                )
                pltpu.sync_copy(
                    shared_counts_vmem.at[pl.ds(grp_cnt_off, p * LANES)],
                    peer_hist_vmem.at[pl.ds(0, p * LANES)],
                )

                all_true = jnp.ones((LANES,), dtype=jnp.bool_)

                def gather_peer(t, woff):
                    m_t = vec_at(peer_hist_vmem, t * LANES)
                    chunks_t = _cdiv_dyn(m_t)
                    aligned_m_t = pl.multiple_of(chunks_t * LANES, LANES)

                    @pl.when(chunks_t > 0)
                    def _():
                        peer_off = pl.multiple_of(
                            (w_slot * num_subcores + group_base + t) * k, LANES
                        )
                        pltpu.sync_copy(
                            shared_idx_vmem.at[pl.ds(peer_off, aligned_m_t)],
                            peer_idx_vmem.at[pl.ds(0, aligned_m_t)],
                        )
                        if return_scores:
                            pltpu.sync_copy(
                                shared_key_vmem.at[pl.ds(peer_off, aligned_m_t)],
                                peer_key_vmem.at[pl.ds(0, aligned_m_t)],
                            )

                        full_chunks = jnp.right_shift(m_t, 4)

                        def append_full(c):
                            plsc.store_compressed(
                                rowbuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                                peer_idx_vmem[pl.ds(c * LANES, LANES)],
                                mask=all_true,
                            )
                            if return_scores:
                                plsc.store_compressed(
                                    keybuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                                    peer_key_vmem[pl.ds(c * LANES, LANES)],
                                    mask=all_true,
                                )

                        plsc.parallel_loop(0, full_chunks, unroll=4)(append_full)

                        tail_rem = jnp.bitwise_and(m_t, jnp.int32(LANES - 1))
                        tail_sel = lane_iota < tail_rem
                        tail_off = woff + full_chunks * LANES
                        plsc.store_compressed(
                            rowbuf_vmem.at[pl.ds(tail_off, LANES)],
                            peer_idx_vmem[pl.ds(full_chunks * LANES, LANES)],
                            mask=tail_sel,
                        )
                        if return_scores:
                            plsc.store_compressed(
                                keybuf_vmem.at[pl.ds(tail_off, LANES)],
                                peer_key_vmem[pl.ds(full_chunks * LANES, LANES)],
                                mask=tail_sel,
                            )

                    return woff + m_t

                plsc.parallel_loop(1, p, unroll=1, carry=m_s)(
                    gather_peer
                )  # pytype: disable=bad-argument-type

                out_off = pl.multiple_of(row * k, LANES)
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, k)],
                    out_hbm.at[pl.ds(out_off, k)],
                )
                if return_scores:
                    pltpu.sync_copy(
                        keybuf_vmem.at[pl.ds(0, k)],
                        keys_hbm.at[pl.ds(out_off, k)],
                    )

    cores_per_chip = num_sc_cores * num_subcores
    # A slice past MAX_SLICE_WORDS only fits in tile memory single-buffered.
    buf_count = 1 if (num_waves == 1 or slice_len > MAX_SLICE_WORDS) else 2
    if bounded_copy:
        # Rows stay in HBM; each wave copies only the chunks below its row's length,
        # into one of two resident buffers while the other wave's row is selected. Every
        # scores_vmem read in _run_step is below walk_chunks * LANES <= the copied
        # extent (whole 64-vector blocks).
        assert bounded_rows is not None and bounded_lens is not None
        assert bounded_out is not None and bounded_sems is not None
        (lens_all, len_cur), (score_sems, out_sems, len_sem) = (
            bounded_lens,
            bounded_sems,
        )
        big, small = (math.gcd(slice_len, c) for c in BOUNDED_CHUNK_WORDS)

        def row_of(wv):
            return wv * cores_per_chip + flat

        for wv in range(num_waves):
            pltpu.make_async_copy(
                lengths_hbm.at[pl.ds(pl.multiple_of(row_of(wv) * LANES, LANES), LANES)],
                lens_all.at[pl.ds(wv * LANES, LANES)],
                len_sem,
            ).start()
        for wv in range(num_waves):
            pltpu.make_async_copy(
                lengths_hbm.at[pl.ds(0, LANES)],
                lens_all.at[pl.ds(wv * LANES, LANES)],
                len_sem,
            ).wait()

        def score_copy(wv, slot, off, size: int):
            return pltpu.make_async_copy(
                scores_hbm.at[
                    pl.ds(pl.multiple_of(row_of(wv) * slice_len + off, size), size)
                ],
                bounded_rows.at[
                    pl.ds(pl.multiple_of(slot * slice_len + off, size), size)
                ],
                score_sems.at[slot],
            )

        def copy_row(wv, slot, wait: bool):
            """The row's live prefix, rounded up to small chunks: big chunks, then small
            ones."""
            length = jnp.minimum(vec_at(lens_all, wv * LANES), n)
            live = jnp.where(
                (row_of(wv) < b) & (length > 0), jnp.minimum(slice_len, length), 0
            )
            words = (live + (small - 1)) // small * small
            nbig = words // big

            def go(i, carry, base, size: int):
                d = score_copy(wv, slot, base + i * size, size)
                d.wait() if wait else d.start()
                return carry

            lax.fori_loop(0, nbig, functools.partial(go, base=0, size=big), 0)
            lax.fori_loop(
                0,
                (words - nbig * big) // small,
                functools.partial(go, base=nbig * big, size=small),
                0,
            )

        def out_copies(wv, slot):
            off = pl.multiple_of(row_of(wv) * k, LANES)
            hbm = (out_hbm, keys_hbm) if return_scores else (out_hbm,)

            def src(j):
                return bounded_out.at[
                    pl.ds(pl.multiple_of((2 * slot + j) * k, LANES), k)
                ]

            return [
                pltpu.make_async_copy(src(j), dst.at[pl.ds(off, k)], out_sems.at[slot])
                for j, dst in enumerate(hbm)
            ]

        copy_row(0, 0, False)

        def wave(wv, carry):
            slot = jnp.bitwise_and(wv, 1)
            copy_row(wv, slot, True)

            @pl.when(wv + 1 < num_waves)
            def _():
                copy_row(wv + 1, 1 - slot, False)

            @pl.when(wv >= 2)
            def _():
                for d in out_copies(wv - 2, slot):
                    d.wait()

            len_cur[...] = lens_all[pl.ds(wv * LANES, LANES)]
            out_base = pl.multiple_of(slot * (2 * k), LANES)
            _run_step(
                _RowRef(bounded_rows, pl.multiple_of(slot * slice_len, LANES)),
                len_cur,
                bounded_out.at[pl.ds(out_base, k)],
                bounded_out.at[pl.ds(out_base + k, k)] if return_scores else None,
                wave=wv,
            )
            for d in out_copies(wv, slot):
                d.start()
            return carry

        lax.fori_loop(0, num_waves, wave, 0)
        for wv in range(max(0, num_waves - 2), num_waves):
            for d in out_copies(wv, wv % 2):
                d.wait()
    elif p == 1:
        in_specs = (
            pl.BlockSpec(
                (slice_len,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
            pl.BlockSpec(
                (LANES,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )
        if return_scores:

            def pipeline_step_p1_scores(
                scores_vmem, len_slice_vmem, out_vmem, keys_vmem
            ):
                _run_step(_RowRef(scores_vmem), len_slice_vmem, out_vmem, keys_vmem)

            out_specs = (
                pl.BlockSpec(
                    (k,),
                    lambda w: (w * cores_per_chip + flat,),
                    pipeline_mode=pl.Buffered(buf_count),
                ),
                pl.BlockSpec(
                    (k,),
                    lambda w: (w * cores_per_chip + flat,),
                    pipeline_mode=pl.Buffered(buf_count),
                ),
            )
            pltpu.emit_pipeline(
                pipeline_step_p1_scores,
                grid=(num_waves,),
                in_specs=in_specs,
                out_specs=out_specs,
            )(scores_hbm, lengths_hbm, out_hbm, keys_hbm)
        else:

            def pipeline_step_p1_idx(scores_vmem, len_slice_vmem, *rest_vmem):
                _run_step(
                    _RowRef(scores_vmem),
                    len_slice_vmem,
                    rest_vmem[-1],
                    None,
                    rest_vmem[0] if dcp_merge else None,
                )

            out_specs = (
                pl.BlockSpec(
                    (k,),
                    lambda w: (w * cores_per_chip + flat,),
                    pipeline_mode=pl.Buffered(buf_count),
                ),
            )
            extra_in = (local_idxs_hbm,) if dcp_merge else ()
            pltpu.emit_pipeline(
                pipeline_step_p1_idx,
                grid=(num_waves,),
                in_specs=(*in_specs, *out_specs) if dcp_merge else in_specs,
                out_specs=out_specs,
            )(scores_hbm, lengths_hbm, *extra_in, out_hbm)
    else:

        def pipeline_step_coop(scores_vmem, len_slice_vmem):
            _run_step(_RowRef(scores_vmem), len_slice_vmem)

        in_specs = (
            pl.BlockSpec(
                (slice_len,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
            pl.BlockSpec(
                (LANES,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )
        pltpu.emit_pipeline(
            pipeline_step_coop,
            grid=(num_waves,),
            in_specs=in_specs,
            out_specs=(),
        )(scores_hbm, lengths_hbm)


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n]
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    local_idxs: jax.Array | None = None,  # i32[b, k]
    p: int = 1,
    write_empty: bool = True,
    return_scores: bool = True,
    scheduling_group_id: int | None = None,
    bounded_copy: bool = False,
    prefilter: bool = False,
    row_floors: jax.Array | None = None,  # i32[b, 2]
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Single-stage SparseCore top-k on 32 subcores.

    When ``p == 1``, each subcore processes a full row independently.
    When ``p > 1``, groups of ``p`` subcores on the same SparseCore cooperatively
    process a row using a shared global histogram in ``VMEM_SHARED``.

    ``scores`` may be f32 or the same values already bitcast to i32; the kernel
    compares raw bits either way.
    """
    b, n = scores.shape
    if bounded_copy and (p != 1 or local_idxs is not None):
        raise ValueError("bounded_copy reads one whole row per subcore (p == 1)")
    if prefilter and (p != 1 or local_idxs is not None or k % LANES):
        raise ValueError(
            f"prefilter needs whole rows per subcore (p == 1), no local_idxs: {p=}"
        )
    info = _tpu_info()
    sc = info.sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    words = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    )
    groups_per_chip = 32 // p
    slice_len = _align_to(n // p, LANES)
    num_waves = _cdiv(b, groups_per_chip)
    padded_b = num_waves * groups_per_chip
    pad_b = padded_b - b
    pad_n = slice_len * p - n
    if pad_b > 0 or pad_n > 0:
        words = jnp.pad(words, ((0, pad_b), (0, pad_n)))

    if prefilter and slice_len % k:
        raise ValueError(f"prefilter reads whole k-column blocks: {slice_len=} % {k=}")
    lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
    if p > 1:
        lengths = jnp.repeat(lengths, p)
    if row_floors is not None:
        if not prefilter or row_floors.shape != (b, 2):
            raise ValueError(
                f"row_floors {row_floors.shape} needs prefilter and shape {(b, 2)}"
            )
        hint = jnp.pad(row_floors.astype(jnp.int32), ((0, padded_b - b), (0, 0)))
        lengths_2d = jnp.pad(
            jnp.concatenate([lengths[:, None], hint], 1), ((0, 0), (0, LANES - 3))
        )
    else:
        lengths_2d = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1)))
    if bounded_copy:
        # Keep the lengths a buffer: XLA folds lengths known at compile time into
        # a literal, which the SparseCore lowering cannot address as an operand.
        lengths_2d = lax.optimization_barrier(lengths_2d)

    extra_inputs = ()
    if local_idxs is not None:
        local_words = local_idxs.astype(jnp.int32)
        if pad_b > 0:
            local_words = jnp.pad(local_words, ((0, pad_b), (0, 0)), constant_values=-1)
        extra_inputs = (local_words.reshape(-1),)

    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    slot_type = jax.ShapeDtypeStruct((padded_b * k,), jnp.int32)
    out_type = (slot_type, slot_type if return_scores else None)

    scratch_types = (
        pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
        pltpu.VMEM((k + LANES,), jnp.int32),  # rowbuf_vmem
        pltpu.VMEM((k + LANES,), jnp.int32) if return_scores else None,  # keybuf_vmem
        pltpu.VMEM((p * NUM_BUCKETS + LANES,), jnp.int32)
        if p > 1
        else None,  # peer_hist_vmem
        pltpu.VMEM((k + LANES,), jnp.int32) if p > 1 else None,  # peer_idx_vmem
        pltpu.VMEM((k + LANES,), jnp.int32)
        if (p > 1 and return_scores)
        else None,  # peer_key_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * NUM_BUCKETS,), jnp.int32)
        if p > 1
        else None,  # shared_hist_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * LANES,), jnp.int32)
        if p > 1
        else None,  # shared_counts_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if p > 1
        else None,  # shared_idx_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if (p > 1 and return_scores)
        else None,  # shared_key_vmem
        pltpu.VMEM((slice_len,), jnp.int32) if prefilter else None,  # cand_idx_vmem
        pltpu.VMEM((2 * slice_len,), jnp.int32)
        if bounded_copy
        else None,  # bounded_rows
        (pltpu.VMEM((num_waves * LANES,), jnp.int32), pltpu.VMEM((LANES,), jnp.int32))
        if bounded_copy
        else None,  # bounded_lens
        pltpu.VMEM((4 * k,), jnp.int32) if bounded_copy else None,  # bounded_out
        (
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA(()),
        )
        if bounded_copy
        else None,  # bounded_sems
    )

    body_fn = functools.partial(
        _topk_body,
        b=b,
        n=n,
        k=k,
        p=p,
        slice_len=slice_len,
        num_waves=num_waves,
        write_empty=write_empty,
        return_scores=return_scores,
        bounded_copy=bounded_copy,
        prefilter=prefilter,
        floors=row_floors is not None,
    )
    if local_idxs is not None:
        orig_body = body_fn

        def body_fn(scores, lengths, idx, *rest):
            return orig_body(scores, lengths, *rest, local_idxs_hbm=idx)

    out = pl.kernel(
        body_fn,
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}",
    )(words.reshape(-1), lengths_2d.reshape(-1), *extra_inputs)
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    # pl.kernel and set_xla_metadata are untyped upstream; both return the
    # out_type pytree here.
    slots, keys = cast(tuple[jax.Array, jax.Array | None], out)
    slots_2d = slots.reshape(padded_b, k)[:b]
    if return_scores:
        assert keys is not None
        keys_2d = keys.reshape(padded_b, k)[:b]
        return slots_2d, keys_2d
    return slots_2d


def class_floors(score_bits: jax.Array, row_lengths: jax.Array, k: int) -> jax.Array:
    """row_floors of the prefilter in XLA: [b, 2] (min over column classes c % k of the
    class max below each row's length, raw bits; whether several classes top out at
    it)."""
    b, n = score_bits.shape
    if n % k:
        raise ValueError(f"class_floors: {n=} % {k=}")
    int_min = jnp.int32(np.iinfo(np.int32).min)
    bits = jnp.where(jnp.arange(n)[None] < row_lengths[:, None], score_bits, int_min)
    cmax = jnp.max(bits.reshape(b, n // k, k), axis=1)
    lim = jnp.min(cmax, axis=1)
    lim = jnp.where(lim >= 0, lim, int_min)
    ties = jnp.sum(cmax == lim[:, None], axis=1) > 1
    return jnp.stack([lim, ties.astype(jnp.int32)], 1)


def _pick_partition(b: int, n: int, k: int) -> int:
    """Picks the power-of-two partition factor P (1..16) per row to maximize

    subcore utilization across subcores while fitting in VMEM and VMEM_SHARED.
    """
    # A cooperative group must fit on one SparseCore's 16 subcores; past that,
    # slices grow beyond MAX_SLICE_WORDS and run single-buffered (~5% slower).
    p_min = min(16, _cdiv(n, MAX_SLICE_WORDS))
    p = 1
    while p < p_min:
        p *= 2

    max_p = min(16, 32 // b) if b < 32 else 1
    while p * 2 <= max_p:
        next_np = n // (p * 2)
        if next_np >= k and next_np >= LANES and (n % (p * 2)) == 0:
            p *= 2
        else:
            break
    return p


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "write_empty_rows",
        "scheduling_group_id",
        "return_scores",
        "bounded_copy",
        "prefilter",
    ),
)
def sparsecore_topk(
    scores: jax.Array,  # f32[b, n] or i32[b, n] of f32 bits
    k: int,
    row_lengths: jax.Array | None = None,  # i32[b], defaults to n
    *,
    write_empty_rows: bool = True,
    scheduling_group_id: int | None = None,
    return_scores: bool = False,
    bounded_copy: bool = False,
    prefilter: bool = False,
    row_floors: jax.Array | None = None,  # i32[b, 2]
) -> jax.Array | tuple[jax.Array, jax.Array]:  # i32[b, k] or (i32[b, k], i32[b, k])
    """Exact top-k indices per row, unsorted, -1 suffix-padded.

    When ``p > 1`` (for ``b < 32`` or ``n > 32K``), subcores on the same
    SparseCore cooperatively compute a global histogram in ``VMEM_SHARED`` to
    find the exact global threshold in a single stage without writing intermediate
    candidates back to HBM.

    ``scores`` may be f32 or i32 holding those f32 bits; the comparison is on
    raw bits either way. row_floors (prefilter): per row the filter floor L (raw bits, a
    valid lower bound of the k-th key: class_floor or any looser one) and a nonzero tie
    hint, which replace the kernel's class-max pass.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D, got {scores.shape}")
    if scores.dtype not in (jnp.float32, jnp.int32):
        raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
    b, n = scores.shape
    if n % LANES != 0:
        raise ValueError(f"{n=} must be a multiple of {LANES}")
    if k % LANES != 0 or not 0 < k <= 4096:
        raise ValueError(f"{k=} must be a positive multiple of {LANES}, at most 4096")

    if row_lengths is None:
        row_lengths = jnp.full((b,), n, jnp.int32)
    else:
        row_lengths = row_lengths.astype(jnp.int32)

    # bounded_copy: one subcore per row copies only the chunks below the row's length
    # (the next row's while it selects this one), instead of every subcore copying its
    # whole slice. With wide buffers and short rows (an indexer sized for max_model_len)
    # most of each row is never read.
    # It needs a full wave of rows (b >= 32) and rows whose buffers fit in tile memory.
    words = _align_to(n, LANES) * (3 if prefilter else 2)
    bounded = bounded_copy and b >= 32 and words <= BOUNDED_MAX_WORDS
    if bounded_copy and not bounded:
        raise ValueError(
            f"bounded_copy needs b >= 32 rows of <= {BOUNDED_MAX_WORDS} buffer "
            f"words: {b=}, {words=}"
        )
    p = 1 if bounded else _pick_partition(b, n, k)
    return _sc_topk_direct(
        scores,
        k,
        row_lengths,
        p=p,
        write_empty=write_empty_rows,
        return_scores=return_scores,
        scheduling_group_id=scheduling_group_id,
        bounded_copy=bounded,
        prefilter=prefilter,
        row_floors=row_floors,
    )


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "scheduling_group_id"),
)
def sparsecore_topk_dcp_merge(
    scores: jax.Array,  # f32[b, dcp_size * k] or i32[b, dcp_size * k]
    local_idxs: jax.Array,  # i32[b, k]
    k: int,
    *,
    dcp_rank: jax.Array,  # i32[]
    dcp_size: int,
    scheduling_group_id: int | None = None,
) -> jax.Array:  # i32[b, k]
    """Fused global top-k threshold selection, owner filter, and prefix compact."""
    b, n = scores.shape
    if n != dcp_size * k or local_idxs.shape != (b, k):
        raise ValueError(
            f"Expected scores {(b, dcp_size * k)} and local_idxs {(b, k)}, got"
            f" {scores.shape} and {local_idxs.shape}"
        )
    ranks = jnp.full((b,), jnp.reshape(dcp_rank.astype(jnp.int32), ()), jnp.int32)
    out = _sc_topk_direct(
        scores,
        k,
        ranks,
        local_idxs=local_idxs,
        p=1,
        write_empty=True,
        return_scores=False,
        scheduling_group_id=scheduling_group_id,
    )
    assert isinstance(out, jax.Array)
    return out

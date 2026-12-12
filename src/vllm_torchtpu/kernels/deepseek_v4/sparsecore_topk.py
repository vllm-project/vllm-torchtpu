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
4. Either way, a subcore fetches only the first ``row_lengths`` words of its
   row (its share of them when P > 1), not the full width N: N follows
   max-model-len, and rows are usually far shorter.

5. ``TPU_SC_TOPK_COOP_V2`` (P > 1 only): the refinement levels run as one
   runtime loop (one copy of their code: the SparseCore call's startup grows
   with program size), each level's peer reduce, scan and bucket search share
   one loop over the histogram, and the winners reach HBM without subcore 0
   pulling its peers one by one -- at P >= 4 every subcore scatters its winners into the
   group's staging slot at its prefix offset; at P = 2 the peer's copies are all
   in flight before the first wait. ``sparsecore_topk_dcp_merge_coop`` splits
   each DCP merge row over P subcores by rank segment instead of one subcore
   per row. All bitwise identical to the default paths.

6. ``TPU_SC_TOPK_ONE_SUBCORE_CAPACITY``: a call whose row width N splits every
   row over P > 1 subcores also holds the P = 1 body, whose slice buffer is
   sized by the capacity instead of N, and runs it when no row of the call is
   longer than the capacity. Bitwise identical: both bodies take the boundary
   ties at the lowest columns, and P > 1 joins its parts in column order.

7. ``TPU_SC_TOPK_RUNTIME_P`` (no DCP merge): P comes from the call's longest
   row, not from N: the smallest power of two whose parts of it fit a subcore,
   but no less than a small batch needs to fill all 32 subcores. N only bounds
   the range. P = 1 runs the lone subcore's own body, a larger P one
   cooperative body with P a runtime value. Rows are read at stride N with no
   padding and written whole into the (B, k) output. Bitwise identical, for
   the same reasons as 6; the capacity of 6 then only adds a P = 1 body below
   a range that starts above 1 (16 rows or fewer).

8. ``TPU_SC_TOPK_SAMPLED_BOUND`` (with 7, P > 1): the L0 and L1 histograms of
   a sample of each row (every FILTER_SAMPLE_STRIDE-th chunk) give a key bound
   that about max(FILTER_TARGET, 2k) of its keys reach; one pass compacts the
   keys at or above it into a survivor buffer, in column order, and the exact
   selection runs on them alone while the next wave's part lands over this
   one (a part too long to double-buffer no longer waits for the whole wave).
   The full-row L0 histogram, whose scatter-add costs per distinct bucket in a
   chunk, and every later full-row pass go away. The survivors hold the top k
   and all of its boundary ties whenever there are at least k of them, which
   the exact L0 total checks; a row with fewer, or with more than FILTER_CAP in
   one part, is fetched again and selected whole. Bitwise identical.

Output rows are the top-k column indices in unspecified order, ``-1``
suffix-padded, matching an exact top-k over the given scores as a set (equal
boundary scores may be broken differently). ``-inf`` scores and positions at
or beyond ``row_lengths`` are never selected. NaNs are unsupported.
"""

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu import envs

LANES = 16
NUM_BUCKETS = 256
# Half of a subcore's slice buffer, in 32-bit words (128KB of the 512KB tile
# memory). Parts up to this long are double-buffered across waves; a longer part
# (up to twice this) fills the whole buffer and is fetched single-buffered.
MAX_SLICE_WORDS = 32 * 1024
# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8
# TPU_SC_TOPK_SAMPLED_BOUND (module docstring, 8): sample every FILTER_SAMPLE_STRIDE-th
# chunk, aim the bound at max(FILTER_TARGET, 2k) keys a row, keep up to FILTER_CAP a
# subcore: twice a whole row's aim at k <= 2048 (at k = 4096 the aim equals the cap,
# so a row whose survivors crowd into one part falls back more often). The survivor
# keys and their columns take 2 * FILTER_CAP words of tile memory together; 16384
# each no longer fits the k = 4096 calls at 1M width.
FILTER_SAMPLE_LOG = 4
FILTER_SAMPLE_STRIDE = 1 << FILTER_SAMPLE_LOG
FILTER_TARGET = 4096
FILTER_CAP = 8192
FILTER_POISON = 1 << 24

L0_SHIFT = 24
REFINEMENT_LEVELS = ((16, 0xFF), (8, 0xFF), (0, 0xFF))
MONO_MASK = 0x7FFFFFFF
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))


def _cdiv(a, b):
    return (a + b - 1) // b


def _align_to(x, a):
    return _cdiv(x, a) * a


def _cdiv_dyn(x):
    return jnp.right_shift(x + (LANES - 1), 4)


def _runtime_log_p(
    longest,  # i32[], the longest row of the call, at most n
    *,
    p: int,
    p_max: int,
    one_subcore_capacity: int = 0,
    p_split: int = 1,
):
    """log2 of the P a range kernel runs: the smallest power of two in
    [p, p_max] whose parts of the longest row fit a subcore.

    With ``one_subcore_capacity`` (then ``p == 1``), the cooperative range
    starts at ``p_split`` (`_batch_partition`) and P = 1 runs only when no row
    is longer than the capacity.
    """
    log_p = sum(
        (longest > (2 * MAX_SLICE_WORDS << i)).astype(jnp.int32) for i in range(4)
    )
    log_p = jnp.clip(log_p, p.bit_length() - 1, p_max.bit_length() - 1)
    if one_subcore_capacity:
        log_p = jnp.where(
            longest <= one_subcore_capacity,
            0,
            jnp.maximum(log_p, p_split.bit_length() - 1),
        )
    return log_p


def _topk_body(
    scores_hbm,  # i32[padded_b * p * slice_len] (fp32 score bits)
    lengths_hbm,  # i32[padded_b + LANES]; the DCP merge: i32[padded_b * LANES]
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
    meta_vmem,
    slices_vmem,
    slice_sems,
    gather_sems=None,
    oidx_vmem=None,
    lidx_vmem=None,
    cand_key_vmem=None,
    cand_col_vmem=None,
    out_sems=None,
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
    rank_major_dcp: int = 0,
    coop_v2: bool = False,
    merge_coop_dcp: int = 0,
    row_stride: int | None = None,
    lengths_vmem: Any = None,
    p1_compact_cap: int = 0,
    sampled_bound: bool = False,
):
    dcp_merge = local_idxs_hbm is not None
    # A runtime P (`_p_from_longest_row`) is a cooperative group of 2 to 16 on
    # the plain wave loop, with the serial winner gather.
    runtime_p = not isinstance(p, int)
    assert not runtime_p or not (dcp_merge or coop_v2 or merge_coop_dcp)
    assert not sampled_bound or (runtime_p and cand_col_vmem is not None)
    lone = not runtime_p and p == 1
    use_p1_compact = (
        lone
        and not dcp_merge
        and p1_compact_cap > 0
        and cand_key_vmem is not None
        and cand_col_vmem is not None
    )
    use_p1_async_out = lone and not dcp_merge and out_sems is not None
    out_stride = k + LANES
    if rank_major_dcp:
        # Unpadded DCP merge (see `_sc_topk_direct`): one wave at P = 1, the
        # row fetched as `rank_major_dcp` k-word pieces.
        assert dcp_merge and p == 1 and num_waves == 1
        assert n == rank_major_dcp * k and slice_len == n
    merge_coop = merge_coop_dcp > 0
    # TPU_SC_TOPK_COOP_V2: the winner gather at P > 1. "shared": each subcore
    # scatters its winners straight into the group's staging slot at its prefix
    # offset (P >= 4: fewer winners per subcore, so the single-word scatter is
    # cheap and the 2 (P - 1) serial peer copies go away); "async": subcore 0's
    # peer copies are all started before the first wait (P == 2, where each
    # subcore holds ~k / 2 winners and the scatter costs more than the copies).
    gather_mode = "serial"
    if coop_v2 and p > 1 and not merge_coop:
        gather_mode = "shared" if p >= 4 else "async"
    level_loop = coop_v2 or merge_coop
    # Same flags: the peer reduce, the scan and (refinement levels) the bucket
    # search run as one loop over the histogram (`reduce_scan`).
    fused_reduce = (coop_v2 or merge_coop) and p > 1
    num_subcores = 16
    num_sc_cores = 2
    # The runtime-P shifts below need power-of-two counts.
    log_subcores = num_subcores.bit_length() - 1
    log_chip_subcores = (num_sc_cores * num_subcores).bit_length() - 1
    assert num_subcores == 1 << log_subcores
    assert num_sc_cores * num_subcores == 1 << log_chip_subcores
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * num_subcores + sub

    if runtime_p:
        log_p = sum(
            jnp.asarray(p > (1 << i)).astype(jnp.int32) for i in range(log_subcores)
        )
        groups_per_core = jnp.right_shift(num_subcores, log_p)
        groups_per_chip = num_sc_cores * groups_per_core
        group_id = jnp.right_shift(sub, log_p)
        s = jnp.bitwise_and(sub, p - 1)
        group_base = group_id * p
        # The wave loop runs the waves of this P, at most `num_waves`:
        # ceil(b / groups_per_chip), where groups_per_chip is
        # 2**(log_chip_subcores - log_p).
        waves = jnp.right_shift(b + groups_per_chip - 1, log_chip_subcores - log_p)
    else:
        log_p = p.bit_length() - 1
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
        waves = num_waves
    col_base = s * slice_len

    lane_iota = jnp.arange(LANES, dtype=jnp.int32)
    neg_inf_key = jnp.int32(KEY_NEG_INF)

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def out_rows(row):
        """The (out, keys) destinations of output row `row`: whole rows of
        (b, k) outputs, else k-word slices of flat ones."""
        if len(out_hbm.shape) == 2:
            return out_hbm.at[row], (keys_hbm.at[row] if return_scores else None)
        out_off = pl.multiple_of(row * k, LANES)
        keys_row = keys_hbm.at[pl.ds(out_off, k)] if return_scores else None
        return out_hbm.at[pl.ds(out_off, k)], keys_row

    def monotone_key(bits):
        m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
        return jnp.bitwise_xor(bits, m)

    def key_window(prefix, shift):
        """Scalar bounds of the key range ``key >> shift == prefix``."""
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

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
        if lone:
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

    def exchange_hist(slot, active_hist):
        """The histogram exchange alone: own histogram out, barrier, the group's
        p in."""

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

    def reduce_scan(bound, thresh=None):
        """glob = running bucket counts of the sum of the group's p histograms,
        chunk by chunk (the sum stays in registers); with `thresh`, also the
        number of buckets whose running count is <= thresh (`find_bucket`).
        Returns (total, that number)."""

        def body(i, carry):
            run, below = carry
            v = peer_hist_vmem[pl.ds(i * LANES, LANES)]
            for t in range(1, p):
                v = v + peer_hist_vmem[pl.ds(t * NUM_BUCKETS + i * LANES, LANES)]
            c = plsc.cumsum(v) + run
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            if thresh is not None:
                below = below + plsc.all_reduce_population_count(c <= thresh)[0]
            return c[LANES - 1], below

        return plsc.parallel_loop(
            0, bound, unroll=2, carry=(jnp.int32(0), jnp.int32(0))
        )(body)  # pytype: disable=bad-argument-type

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

    def scan_and_find(bound, thresh):
        def body(i, carry):
            run, below = carry
            c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + run
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            below = below + plsc.all_reduce_population_count(c <= thresh)[0]
            return c[LANES - 1], below

        return plsc.parallel_loop(
            0, bound, unroll=2, carry=(jnp.int32(0), jnp.int32(0))
        )(body)  # pytype: disable=bad-argument-type

    def _run_step(
        scores_vmem,
        len_slice_vmem,
        out_vmem: Any = None,
        keys_vmem: Any = None,
        local_idxs_vmem: Any = None,
        *,
        w: Any = None,
        row_len: Any = None,
        col_lo: Any = None,
        col_cap: Any = None,
        merge_owner: Any = None,
        out_base: Any = 0,
        refetch: Any = None,
        view: Any = None,
        prefetch: Any = None,
    ):
        """One wave. The wave loop passes the wave, its row length and this
        subcore's column range; the DCP merge's emit_pipeline reads them off
        the grid and the lengths block.

        With the sampled bound (`refetch`), `view(True)` is the buffer the
        survivors are compacted into and `view(False)` this wave's part
        (`scores_vmem`); `prefetch` starts the next wave's fetch over the part,
        once: right after the compaction when the survivors are selected, else
        after the last read of the part."""
        if w is None:
            w = pl.program_id(0)
        row = (
            w * (num_sc_cores * num_subcores) + flat
            if lone
            else w * groups_per_chip + core * groups_per_core + group_id
        )
        active = row < b
        if row_len is not None:
            row_eff_len = row_len
        elif dcp_merge:
            row_eff_len = jnp.int32(n)
        else:
            row_eff_len = jnp.minimum(vec_at(len_slice_vmem, 0), n)
        row_eff_len = jnp.where(active, row_eff_len, 0)
        lo = col_base if col_lo is None else col_lo

        if lone:
            i_hi = jnp.where(row_eff_len > 0, jnp.minimum(slice_len, row_eff_len), 0)
        else:
            cap = slice_len if col_cap is None else col_cap
            i_hi = jnp.clip(row_eff_len - lo, 0, cap)
        walk_chunks = _cdiv_dyn(i_hi)

        def mask_tail(n_valid, chunks, ref=None):
            ref = scores_vmem if ref is None else ref

            @pl.when(n_valid > 0)
            def _():
                tail = (chunks - 1) * LANES
                ref[pl.ds(tail, LANES)] = jnp.where(
                    tail + lane_iota < n_valid,
                    ref[pl.ds(tail, LANES)],
                    jnp.int32(BITS_NEG_INF),
                )

        def hist0_on(ref):
            def hist0_body(i):
                key = monotone_key(ref[pl.ds(i * LANES, LANES)])
                ref[pl.ds(i * LANES, LANES)] = key
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                hist_add(bucket, key > neg_inf_key)

            return hist0_body

        use_filter = refetch is not None
        filtered = jnp.bool_(False)
        hist_view = scores_vmem
        if use_filter:
            assert view is not None and prefetch is not None
            # The sampled bound (module docstring, 8): the sample's L0 and L1
            # histograms, then the keys at or above the bound compacted into
            # `view(True)`, their columns in cand_col_vmem, so the next part can
            # land over this one while the selection runs on them.
            mask_tail(i_hi, walk_chunks)
            sample_chunks = jnp.right_shift(
                walk_chunks + (FILTER_SAMPLE_STRIDE - 1), FILTER_SAMPLE_LOG
            )
            zero_hist(NUM_BUCKETS // LANES)

            def sample0_body(j):
                key = monotone_key(
                    scores_vmem[pl.ds(j * (FILTER_SAMPLE_STRIDE * LANES), LANES)]
                )
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, sample_chunks, unroll=4)(sample0_body)
            sync_and_reduce_hist(0, active)
            total_s = scan_glob(NUM_BUCKETS // LANES)
            # Twice k at least, so a typical row clears k with room for sampling noise.
            rank_s = jnp.int32(max(FILTER_TARGET, 2 * k) // FILTER_SAMPLE_STRIDE)
            use_rows = active & (total_s > rank_s)
            b_s = find_bucket(NUM_BUCKETS // LANES, total_s - rank_s)
            cum_at_s = vec_at(glob_vmem, b_s)
            quota_s = rank_s - (total_s - cum_at_s)
            prefix_s = b_s - jnp.int32(NUM_BUCKETS // 2)
            lo_s, hi_s = key_window(prefix_s, jnp.int32(L0_SHIFT))
            zero_hist(NUM_BUCKETS // LANES)

            def sample1_body(j):
                key = monotone_key(
                    scores_vmem[pl.ds(j * (FILTER_SAMPLE_STRIDE * LANES), LANES)]
                )
                match = (key > lo_s) & (key <= hi_s)
                bucket = jnp.bitwise_and(jnp.right_shift(key, 16), jnp.int32(0xFF))
                hist_add(bucket, match)

            plsc.parallel_loop(0, jnp.where(use_rows, sample_chunks, 0), unroll=4)(
                sample1_body
            )
            sync_and_reduce_hist(1, use_rows)
            in_bucket_s = scan_glob(jnp.where(use_rows, NUM_BUCKETS // LANES, 0))
            b1_s = find_bucket(NUM_BUCKETS // LANES, in_bucket_s - quota_s)
            gate_s, _ = key_window(jnp.left_shift(prefix_s, 8) | b1_s, jnp.int32(16))

            surv_vmem = view(True)

            def compact_body(i, woff):
                bits = scores_vmem[pl.ds(i * LANES, LANES)]
                surv = monotone_key(bits) > gate_s
                plsc.store_compressed(
                    surv_vmem.at[pl.ds(jnp.minimum(woff, FILTER_CAP), LANES)],
                    bits,
                    mask=surv,
                )
                plsc.store_compressed(
                    # pyrefly: ignore[missing-attribute]
                    cand_col_vmem.at[pl.ds(jnp.minimum(woff, FILTER_CAP), LANES)],
                    lo + i * LANES + lane_iota,
                    mask=surv,
                )
                return woff + plsc.all_reduce_population_count(surv)[0]

            # The stubs pick parallel_loop's carry-less overload (returning
            # None); the loop returns the final carry.
            n_surv = cast(
                jax.Array,
                plsc.parallel_loop(
                    0,
                    jnp.where(use_rows, walk_chunks, 0),
                    unroll=4,
                    carry=jnp.int32(0),
                )(compact_body),  # pytype: disable=bad-argument-type
            )
            pl.when(use_rows)(prefetch)
            # Past FILTER_CAP the part is poisoned below and selected whole; the
            # walks stay inside the survivor buffer meanwhile.
            n_kept = jnp.minimum(n_surv, FILTER_CAP)
            surv_chunks = _cdiv_dyn(n_kept)
            mask_tail(jnp.where(use_rows, n_kept, 0), surv_chunks, surv_vmem)
            hist_chunks = jnp.where(use_rows, surv_chunks, walk_chunks)
            hist_view = view(use_rows)
        else:
            mask_tail(i_hi, walk_chunks)
            hist_chunks = walk_chunks

        zero_hist(NUM_BUCKETS // LANES)
        plsc.parallel_loop(0, hist_chunks, unroll=SCAN_UNROLL)(hist0_on(hist_view))
        if use_filter:
            # A part with more survivors than cand_col_vmem holds poisons the
            # group's total, so the whole group takes the fallback below.
            # pyrefly: ignore[unbound-name]
            @pl.when(use_rows & (n_surv > FILTER_CAP))
            def _():
                # One bucket: 16 poisoned parts stay far below int32 overflow.
                glob_vmem[pl.ds(0, LANES)] = glob_vmem[pl.ds(0, LANES)] + jnp.where(
                    lane_iota == 0, FILTER_POISON, 0
                )

        if fused_reduce:
            exchange_hist(0, active)
            total, _ = reduce_scan(NUM_BUCKETS // LANES)
        else:
            sync_and_reduce_hist(0, active)
            # scan_glob returns parallel_loop's carry (typed None, as above).
            total = cast(jax.Array, scan_glob(NUM_BUCKETS // LANES))

        if use_filter:
            fallback = use_rows & ((total < k) | (total >= FILTER_POISON))

            @pl.when(fallback)
            def _():
                refetch()
                mask_tail(i_hi, walk_chunks)

            zero_hist(jnp.where(fallback, NUM_BUCKETS // LANES, 0))
            plsc.parallel_loop(
                0, jnp.where(fallback, walk_chunks, 0), unroll=SCAN_UNROLL
            )(hist0_on(scores_vmem))
            sync_and_reduce_hist(2, fallback)
            total_fb = cast(
                jax.Array, scan_glob(jnp.where(fallback, NUM_BUCKETS // LANES, 0))
            )
            total = jnp.where(fallback, total_fb, total)
            filtered = use_rows & ~fallback
            # pyrefly: ignore[unbound-name]
            walk_chunks = jnp.where(filtered, surv_chunks, walk_chunks)
            # The levels and the emit read the selected keys from here on.
            scores_vmem = view(filtered)
        keep_all = total <= k

        b_star = find_bucket(NUM_BUCKETS // LANES, total - k)
        cum_at = vec_at(glob_vmem, b_star)
        cum_lo = jnp.where(b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0)
        c_hi = total - cum_at
        cnt = cum_at - cum_lo
        quota = k - c_hi

        prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
        shift = jnp.int32(L0_SHIFT)
        done = keep_all | (quota == cnt)

        compacted = jnp.bool_(False)
        comp_chunks = jnp.int32(0)

        def level(
            lvl_shift,
            slot,
            prefix,
            shift,
            c_hi,
            quota,
            cnt,
            done,
            lvl_mask=0xFF,
            comp_state=None,
            allow_compact=False,
        ) -> Any:
            hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
            zero_hist(hist_bound)
            lo_excl, hi_incl = key_window(prefix, shift)

            if comp_state is not None:
                # comp_state is passed only under use_p1_compact, which
                # requires both candidate buffers.
                assert cand_key_vmem is not None and cand_col_vmem is not None
                c_flag, c_chunks = comp_state
                if allow_compact:
                    n_surv = c_hi + cnt
                    do_compact = (
                        (~done)
                        & (~c_flag)
                        & (n_surv <= p1_compact_cap)
                        & (n_surv * 3 < i_hi * 2)
                    )
                else:
                    do_compact = jnp.bool_(False)

                def ref_body_comp(i):
                    key = cand_key_vmem[pl.ds(i * LANES, LANES)]
                    match = (key > lo_excl) & (key <= hi_incl)
                    bucket = jnp.bitwise_and(
                        jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                    )
                    hist_add(bucket, match)

                plsc.parallel_loop(
                    0,
                    jnp.where((~done) & c_flag, c_chunks, 0),
                    unroll=SCAN_UNROLL,
                )(ref_body_comp)

                if allow_compact:

                    def ref_body_compact(i, woff):
                        key = scores_vmem[pl.ds(i * LANES, LANES)]
                        surv = key > lo_excl
                        match = surv & (key <= hi_incl)
                        bucket = jnp.bitwise_and(
                            jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                        )
                        hist_add(bucket, match)
                        plsc.store_compressed(
                            cand_key_vmem.at[pl.ds(woff, LANES)],
                            key,
                            mask=surv,
                        )
                        plsc.store_compressed(
                            cand_col_vmem.at[pl.ds(woff, LANES)],
                            i * LANES + lane_iota,
                            mask=surv,
                        )
                        return woff + plsc.all_reduce_population_count(surv)[0]

                    # jnp.int32(0) is untyped in the stubs, so the carry-less
                    # overload (returning None) is picked; the loop returns
                    # the final carry.
                    n_comp = cast(
                        jax.Array,
                        plsc.parallel_loop(
                            0,
                            jnp.where(do_compact, walk_chunks, 0),
                            unroll=4,
                            carry=jnp.int32(0),
                        )(ref_body_compact),  # pytype: disable=bad-argument-type
                    )
                    new_cc = _cdiv_dyn(n_comp)

                    @pl.when(do_compact & (n_comp > 0))
                    def _():
                        tail = (new_cc - 1) * LANES
                        cand_key_vmem[pl.ds(tail, LANES)] = jnp.where(
                            tail + lane_iota < n_comp,
                            cand_key_vmem[pl.ds(tail, LANES)],
                            neg_inf_key,
                        )

                    c_chunks = jnp.where(do_compact, new_cc, c_chunks)
                    c_flag = c_flag | do_compact

                def ref_body_uncomp(i):
                    key = scores_vmem[pl.ds(i * LANES, LANES)]
                    match = (key > lo_excl) & (key <= hi_incl)
                    bucket = jnp.bitwise_and(
                        jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                    )
                    hist_add(bucket, match)

                plsc.parallel_loop(
                    0,
                    jnp.where((~done) & (~c_flag), walk_chunks, 0),
                    unroll=SCAN_UNROLL,
                )(ref_body_uncomp)
                next_comp_state = (c_flag, c_chunks)
            else:
                active_walk = jnp.where(done, 0, walk_chunks)

                def ref_body(i):
                    key = scores_vmem[pl.ds(i * LANES, LANES)]
                    match = (key > lo_excl) & (key <= hi_incl)
                    bucket = jnp.bitwise_and(
                        jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                    )
                    hist_add(bucket, match)

                plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)
                next_comp_state = None

            if fused_reduce:
                # This level's histogram total is the previous level's boundary
                # bucket count `cnt`, so the bucket search shares the loop.
                exchange_hist(slot, ~done)
                sub_total = cnt
                _, b2 = reduce_scan(hist_bound, cnt - quota)
            elif lone and (use_p1_compact or use_p1_async_out):
                sub_total = cnt
                _, b2 = scan_and_find(hist_bound, cnt - quota)
            else:
                sync_and_reduce_hist(slot, ~done)
                sub_total = scan_glob(hist_bound)
                b2 = find_bucket(hist_bound, sub_total - quota)
            cum_at2 = vec_at(glob_vmem, b2)
            cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
            c_above2 = sub_total - cum_at2
            cnt2 = cum_at2 - cum_lo2
            quota2 = quota - c_above2

            width = shift - lvl_shift
            new_prefix = jnp.left_shift(prefix, width) | b2
            new_done = done | (quota2 == cnt2) | (quota2 == 0)

            prefix = jnp.where(done, prefix, new_prefix)
            shift = jnp.where(done, shift, jnp.int32(lvl_shift))
            c_hi = jnp.where(done, c_hi, c_hi + c_above2)
            quota = jnp.where(done, quota, quota2)
            cnt = jnp.where(done, cnt, cnt2)
            res = (prefix, shift, c_hi, quota, cnt, new_done)
            if next_comp_state is not None:
                return res, next_comp_state
            return res

        carry = (prefix, shift, c_hi, quota, cnt, done)
        if level_loop:
            # One copy of the level code; shifts 16, 8, 0 and exchange slots 1, 0, 1.
            assert REFINEMENT_LEVELS == ((16, 0xFF), (8, 0xFF), (0, 0xFF))

            def lvl_iter(i, c):
                return level(
                    jnp.int32(16) - jnp.int32(8) * i, jnp.bitwise_and(i + 1, 1), *c
                )

            carry = lax.fori_loop(0, len(REFINEMENT_LEVELS), lvl_iter, carry)
        elif use_p1_compact:
            comp_state = (compacted, comp_chunks)
            for lvl_idx, (lvl_shift, lvl_mask) in enumerate(REFINEMENT_LEVELS, start=1):
                carry, comp_state = level(
                    lvl_shift,
                    lvl_idx % 2,
                    *carry,
                    lvl_mask=lvl_mask,
                    comp_state=comp_state,
                    allow_compact=(lvl_idx <= 2),
                )
            compacted, comp_chunks = comp_state
        else:
            for lvl_idx, (lvl_shift, lvl_mask) in enumerate(REFINEMENT_LEVELS, start=1):
                carry = level(lvl_shift, lvl_idx % 2, *carry, lvl_mask=lvl_mask)
        prefix, shift, c_hi, quota, cnt, done = carry

        if callable(merge_owner):
            # Cooperative merge: the rank and this row's local slots were fetched
            # in flight with the levels; wait for them only now.
            merge_owner = merge_owner()

        def fill_body(i):
            rowbuf_vmem[pl.ds(out_base + i * LANES, LANES)] = jnp.full(
                (LANES,), -1, jnp.int32
            )
            if return_scores:
                keybuf_vmem[pl.ds(out_base + i * LANES, LANES)] = jnp.full(
                    (LANES,), BITS_NEG_INF, jnp.int32
                )

        if lone:
            fill_bound = (
                k // LANES if dcp_merge else jnp.where(total < k, k // LANES, 0)
            )
        elif merge_coop:
            fill_bound = jnp.where(merge_owner & active, k // LANES, 0)
        else:
            fill_bound = jnp.where((s == 0) & (total < k), k // LANES, 0)
        plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)
        if gather_mode == "shared":
            # A short row's padding goes into the group's staging slot before the
            # counts barrier; the winners overwrite its prefix after it.
            @pl.when((s == 0) & (total < k) & active)
            def _():
                go = pl.multiple_of(
                    (jnp.bitwise_and(w, jnp.int32(1)) * num_subcores + group_base) * k,
                    LANES,
                )
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, k)], shared_idx_vmem.at[pl.ds(go, k)]
                )
                if return_scores:
                    pltpu.sync_copy(
                        keybuf_vmem.at[pl.ds(0, k)], shared_key_vmem.at[pl.ds(go, k)]
                    )

        lo_excl, hi_incl = key_window(prefix, shift)
        if lone:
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
            emitter = active if merge_owner is None else (active & merge_owner)
            emit_chunks = jnp.where(emitter, k // LANES, 0)

            def count_prior_ties(i, rank):
                key = scores_vmem[pl.ds(i * LANES, LANES)]
                in_set = (key > lo_excl) & (key <= hi_incl)
                return rank + plsc.all_reduce_population_count(in_set)[0]

            prior_ties = plsc.parallel_loop(
                0,
                jnp.where((~whole_bucket) & emitter, score_chunk_base, 0),
                unroll=4,
                carry=jnp.int32(0),
                # pyrefly: ignore[bad-argument-type]
            )(count_prior_ties)
        else:
            score_chunk_base = 0
            emit_chunks = jnp.where(active, walk_chunks, 0)
            prior_ties = jnp.int32(0)

        def emit_with_col(woff, key, col_offset, sel):
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(out_base + woff, LANES)],
                col_offset,
                mask=sel,
            )
            if return_scores:
                plsc.store_compressed(
                    keybuf_vmem.at[pl.ds(out_base + woff, LANES)],
                    monotone_key(key),
                    mask=sel,
                )
            return woff + plsc.all_reduce_population_count(sel)[0]

        def emit(i, woff, key, sel):
            if dcp_merge:
                col_offset = local_idxs_vmem[pl.ds(i * LANES, LANES)]
                sel = sel & (col_offset >= 0)
            else:
                col_offset = (
                    i * LANES + lane_iota if lone else lo + i * LANES + lane_iota
                )
                if use_filter:
                    # Clamped: the load runs on unfiltered rows' longer walks too.
                    # pyrefly: ignore[unsupported-operation]
                    surv_col = cand_col_vmem[
                        pl.ds(jnp.minimum(i * LANES, FILTER_CAP), LANES)
                    ]
                    col_offset = jnp.where(filtered, surv_col, col_offset)
            return emit_with_col(woff, key, col_offset, sel)

        if use_p1_compact:
            comp_emit_chunks = jnp.where(active & compacted, comp_chunks, 0)
            uncomp_emit_chunks = jnp.where(active & (~compacted), walk_chunks, 0)

            def emit_whole_comp(i, woff):
                key = cand_key_vmem[pl.ds(i * LANES, LANES)]
                col_offset = cand_col_vmem[pl.ds(i * LANES, LANES)]
                return emit_with_col(woff, key, col_offset, key > gate)

            # The loop returns the final carry (see `n_comp` above).
            m_whole_c = cast(
                jax.Array,
                plsc.parallel_loop(
                    0,
                    jnp.where(whole_bucket, comp_emit_chunks, 0),
                    unroll=SCAN_UNROLL,
                    carry=jnp.int32(0),
                )(emit_whole_comp),  # pytype: disable=bad-argument-type
            )

            def emit_ranked_comp(i, carry):
                woff, rank = carry
                key = cand_key_vmem[pl.ds(i * LANES, LANES)]
                col_offset = cand_col_vmem[pl.ds(i * LANES, LANES)]
                in_set = key > lo_excl
                strict = key > hi_incl
                tie_rank = (
                    plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
                    + rank
                )
                sel = strict | (in_set & (tie_rank <= my_take))
                return emit_with_col(woff, key, col_offset, sel), tie_rank[LANES - 1]

            m_ranked_c, _ = plsc.parallel_loop(
                0,
                jnp.where(whole_bucket, 0, comp_emit_chunks),
                unroll=4,
                carry=(jnp.int32(0), prior_ties),
            )(emit_ranked_comp)

            def emit_whole(i, woff):
                key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
                return emit(i, woff, key, key > gate)

            m_whole_u = cast(
                jax.Array,
                plsc.parallel_loop(
                    0,
                    jnp.where(whole_bucket, uncomp_emit_chunks, 0),
                    unroll=SCAN_UNROLL,
                    carry=jnp.int32(0),
                )(emit_whole),  # pytype: disable=bad-argument-type
            )

            def emit_ranked(i, carry):
                woff, rank = carry
                key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
                in_set = key > lo_excl
                strict = key > hi_incl
                tie_rank = (
                    plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
                    + rank
                )
                sel = strict | (in_set & (tie_rank <= my_take))
                return emit(i, woff, key, sel), tie_rank[LANES - 1]

            m_ranked_u, _ = plsc.parallel_loop(
                0,
                jnp.where(whole_bucket, 0, uncomp_emit_chunks),
                unroll=4,
                carry=(jnp.int32(0), prior_ties),
            )(emit_ranked)
            m_whole = jnp.where(compacted, m_whole_c, m_whole_u)
            m_ranked = jnp.where(compacted, m_ranked_c, m_ranked_u)
        else:

            def emit_whole(i, woff):
                key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
                return emit(i, woff, key, key > gate)

            m_whole = plsc.parallel_loop(
                0,
                jnp.where(whole_bucket, emit_chunks, 0),
                unroll=SCAN_UNROLL,
                carry=jnp.int32(0),
            )(emit_whole)  # pytype: disable=bad-argument-type

            def emit_ranked(i, carry):
                woff, rank = carry
                key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
                in_set = key > lo_excl
                strict = key > hi_incl
                tie_rank = (
                    plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
                    + rank
                )
                sel = strict | (in_set & (tie_rank <= my_take))
                return emit(i, woff, key, sel), tie_rank[LANES - 1]

            m_ranked, _ = plsc.parallel_loop(
                0,
                jnp.where(whole_bucket, 0, emit_chunks),
                unroll=4,
                carry=(jnp.int32(0), prior_ties),
            )(emit_ranked)

        if use_filter:
            # pyrefly: ignore[unbound-name]
            pl.when(~use_rows | fallback)(prefetch)

        if merge_coop:
            # Only the subcore holding this rank's own segment emits; it writes the
            # row itself (no winner gather).
            @pl.when(active & merge_owner)
            def _():
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, k)],
                    out_hbm.at[pl.ds(pl.multiple_of(row * k, LANES), k)],
                )

            return
        if lone and out_vmem is None:
            if not use_p1_async_out:
                # The wave loop has no pipeline output block: write the row out.
                out_dst, keys_dst = out_rows(row)
                pltpu.sync_copy(rowbuf_vmem.at[pl.ds(0, k)], out_dst)
                if return_scores:
                    pltpu.sync_copy(keybuf_vmem.at[pl.ds(0, k)], keys_dst)
        elif lone:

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
            should_write = active & (jnp.bool_(write_empty) | (row_eff_len > 0))

            def copies(pairs, sems):
                """Starts every (src, dst) copy, then waits for all of them."""
                cps = [
                    pltpu.make_async_copy(src, dst, sems.at[i])
                    for i, (src, dst) in enumerate(pairs)
                ]
                for c in cps:
                    c.start()
                for c in cps:
                    c.wait()

            if gather_mode == "shared":
                # Counts barrier, then every subcore scatters its m_s winners into
                # the group's staging slot (slot `group_base`, unused by the serial
                # gather) at its prefix offset; after the second barrier subcore 0
                # copies the slot out. Same order: the parts are in column order.
                grp_out = (w_slot * num_subcores + group_base) * k
                assert oidx_vmem is not None and gather_sems is not None
                plsc.subcore_barrier()

                @pl.when(active)
                def _():
                    grp_cnt_off = pl.multiple_of(
                        (w_slot * num_subcores + group_base) * LANES, LANES
                    )
                    pltpu.sync_copy(
                        shared_counts_vmem.at[pl.ds(grp_cnt_off, p * LANES)],
                        peer_hist_vmem.at[pl.ds(0, p * LANES)],
                    )

                    def before(t, acc):
                        return acc + jnp.where(
                            t < s, vec_at(peer_hist_vmem, t * LANES), 0
                        )

                    # pyrefly: ignore[bad-argument-type]
                    pfx = plsc.parallel_loop(0, p, unroll=1, carry=jnp.int32(0))(before)

                    def offsets(c):
                        oidx_vmem[pl.ds(c * LANES, LANES)] = (
                            # pyrefly: ignore[unsupported-operation]
                            grp_out + pfx + c * LANES + lane_iota
                        )

                    plsc.parallel_loop(0, chunks_s, unroll=4)(offsets)

                    @pl.when(m_s > 0)
                    def _():
                        dst_idx = oidx_vmem.at[pl.ds(0, m_s)]
                        pairs = [
                            (rowbuf_vmem.at[pl.ds(0, m_s)], shared_idx_vmem.at[dst_idx])
                        ]
                        if return_scores:
                            pairs.append(
                                (
                                    keybuf_vmem.at[pl.ds(0, m_s)],
                                    shared_key_vmem.at[dst_idx],
                                )
                            )
                        copies(pairs, gather_sems)

                plsc.subcore_barrier()

                @pl.when((s == 0) & should_write)
                def _():
                    out_dst, keys_dst = out_rows(row)
                    go = pl.multiple_of(grp_out, LANES)
                    pairs = [(shared_idx_vmem.at[pl.ds(go, k)], out_dst)]
                    if return_scores:
                        pairs.append((shared_key_vmem.at[pl.ds(go, k)], keys_dst))
                    copies(pairs, gather_sems)

                return

            @pl.when(active & (s > 0) & (chunks_s > 0))
            def _():
                base_off = pl.multiple_of((w_slot * num_subcores + sub) * k, LANES)
                pairs = [
                    (
                        rowbuf_vmem.at[pl.ds(0, aligned_m_s)],
                        shared_idx_vmem.at[pl.ds(base_off, aligned_m_s)],
                    )
                ]
                if return_scores:
                    pairs.append(
                        (
                            keybuf_vmem.at[pl.ds(0, aligned_m_s)],
                            shared_key_vmem.at[pl.ds(base_off, aligned_m_s)],
                        )
                    )
                if gather_mode == "async":
                    copies(pairs, gather_sems)
                else:
                    for src, dst in pairs:
                        pltpu.sync_copy(src, dst)

            plsc.subcore_barrier()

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

                def append(src_idx, src_key, woff, m_t):
                    full_chunks = jnp.right_shift(m_t, 4)

                    def append_full(c):
                        plsc.store_compressed(
                            rowbuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                            src_idx[pl.ds(c * LANES, LANES)],
                            mask=all_true,
                        )
                        if return_scores:
                            plsc.store_compressed(
                                keybuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                                src_key[pl.ds(c * LANES, LANES)],
                                mask=all_true,
                            )

                    plsc.parallel_loop(0, full_chunks, unroll=4)(append_full)

                    tail_rem = jnp.bitwise_and(m_t, jnp.int32(LANES - 1))
                    tail_sel = lane_iota < tail_rem
                    tail_off = woff + full_chunks * LANES
                    plsc.store_compressed(
                        rowbuf_vmem.at[pl.ds(tail_off, LANES)],
                        src_idx[pl.ds(full_chunks * LANES, LANES)],
                        mask=tail_sel,
                    )
                    if return_scores:
                        plsc.store_compressed(
                            keybuf_vmem.at[pl.ds(tail_off, LANES)],
                            src_key[pl.ds(full_chunks * LANES, LANES)],
                            mask=tail_sel,
                        )

                def peer_copy(t, dst_off, sem_base=None):
                    m_t = vec_at(peer_hist_vmem, t * LANES)
                    chunks_t = _cdiv_dyn(m_t)
                    aligned_m_t = pl.multiple_of(chunks_t * LANES, LANES)
                    peer_off = pl.multiple_of(
                        (w_slot * num_subcores + group_base + t) * k, LANES
                    )
                    pairs = [
                        (
                            shared_idx_vmem.at[pl.ds(peer_off, aligned_m_t)],
                            peer_idx_vmem.at[pl.ds(dst_off, aligned_m_t)],
                        )
                    ]
                    if return_scores:
                        pairs.append(
                            (
                                shared_key_vmem.at[pl.ds(peer_off, aligned_m_t)],
                                peer_key_vmem.at[pl.ds(dst_off, aligned_m_t)],
                            )
                        )
                    cps = None
                    if sem_base is not None:
                        assert gather_sems is not None
                        cps = [
                            pltpu.make_async_copy(
                                src, dst, gather_sems.at[sem_base + i]
                            )
                            for i, (src, dst) in enumerate(pairs)
                        ]
                    return m_t, chunks_t, pairs, cps

                if gather_mode == "async":
                    # Every peer's copies in flight (own semaphores) before the
                    # first wait, then appended in subcore order.
                    stride = k + LANES

                    def start_peer(t, c):
                        _, chunks_t, _, cps = peer_copy(
                            t, pl.multiple_of(t * stride, LANES), 2 * t
                        )

                        assert cps is not None

                        @pl.when(chunks_t > 0)
                        def _():
                            for cp in cps:
                                cp.start()

                        return c

                    lax.fori_loop(1, p, start_peer, jnp.int32(0))

                    def append_peer(t, woff):
                        dst = pl.multiple_of(t * stride, LANES)
                        m_t, chunks_t, _, cps = peer_copy(t, dst, 2 * t)
                        assert cps is not None

                        @pl.when(chunks_t > 0)
                        def _():
                            for cp in cps:
                                cp.wait()
                            append(
                                peer_idx_vmem.at[pl.ds(dst, stride)],
                                peer_key_vmem.at[pl.ds(dst, stride)]
                                if return_scores
                                else None,
                                woff,
                                m_t,
                            )

                        return woff + m_t

                    lax.fori_loop(1, p, append_peer, m_s)
                else:

                    def gather_peer(t, woff):
                        m_t, chunks_t, pairs, _ = peer_copy(t, 0)

                        @pl.when(chunks_t > 0)
                        def _():
                            for src, dst in pairs:
                                pltpu.sync_copy(src, dst)
                            append(peer_idx_vmem, peer_key_vmem, woff, m_t)

                        return woff + m_t

                    plsc.parallel_loop(1, p, unroll=1, carry=m_s)(
                        gather_peer
                    )  # pytype: disable=bad-argument-type

                out_dst, keys_dst = out_rows(row)
                pairs = [(rowbuf_vmem.at[pl.ds(0, k)], out_dst)]
                if return_scores:
                    pairs.append((keybuf_vmem.at[pl.ds(0, k)], keys_dst))
                if gather_mode == "async":
                    copies(pairs, gather_sems)
                else:
                    for src, dst in pairs:
                        pltpu.sync_copy(src, dst)

    cores_per_chip = num_sc_cores * num_subcores

    def _rank_major_merge(local_idxs_hbm):
        # Subcore `flat` owns row `flat` if `flat < b`. Its `n = dcp * k`
        # scores are rank-major in HBM -- rank r's list for every row, then
        # rank r + 1's (the flat candidate all-gather) -- so the row is `dcp`
        # k-word pieces at stride `b * k`, landed back to back in VMEM: the
        # same `n` words, in the same order, as the padded path's row. The
        # row's rank and local slots are only read at emission and travel on
        # their own semaphore, in flight with the score pieces. Subcores past
        # `b` read and write nothing (P = 1 has no barriers to keep).
        assert meta_vmem is not None and slices_vmem is not None
        assert slice_sems is not None and lidx_vmem is not None
        row = flat
        active_row = row < b
        num_dmas = jnp.where(active_row, rank_major_dcp, 0)
        meta_copies = (
            pltpu.make_async_copy(
                lengths_hbm.at[pl.ds(pl.multiple_of(row * LANES, LANES), LANES)],
                meta_vmem.at[pl.ds(0, LANES)],
                slice_sems.at[1],
            ),
            pltpu.make_async_copy(
                local_idxs_hbm.at[pl.ds(pl.multiple_of(row * k, LANES), k)],
                lidx_vmem.at[pl.ds(0, k)],
                slice_sems.at[1],
            ),
        )

        def piece(r):
            return pltpu.make_async_copy(
                scores_hbm.at[pl.ds(pl.multiple_of((r * b + row) * k, LANES), k)],
                slices_vmem.at[pl.ds(pl.multiple_of(r * k, LANES), k)],
                slice_sems.at[0],
            )

        @pl.when(active_row)
        def _():
            for c in meta_copies:
                c.start()

        @pl.loop(0, num_dmas)
        def _(r):
            piece(r).start()

        @pl.loop(0, num_dmas)
        def _(r):
            piece(r).wait()

        @pl.when(active_row)
        def _():
            for c in meta_copies:
                c.wait()
            # No pipeline output block: `_run_step` writes the row out itself.
            _run_step(
                slices_vmem,
                meta_vmem,
                None,
                None,
                lidx_vmem,
                w=jnp.int32(0),
                row_len=jnp.int32(n),
            )

    if merge_coop:
        # Cooperative DCP merge (`sparsecore_topk_dcp_merge_coop`): one wave, p
        # subcores per row, subcore s holding rank segments [s * S, (s + 1) * S)
        # of the row (S = dcp / p segments of k words, at stride b * k in the flat
        # rank-major all-gather). The radix select is the cooperative path above;
        # only the subcore holding this rank's own segment emits. The rank and
        # this row's local slots are fetched by every subcore of the row in
        # flight with the segments and the levels, and waited for only before
        # emission.
        assert num_waves == 1 and p > 1 and dcp_merge
        segs = merge_coop_dcp // p
        row = core * groups_per_core + group_id
        active_row = row < b
        safe_row = jnp.minimum(row, b - 1)
        assert lidx_vmem is not None
        assert local_idxs_hbm is not None
        rank_copy = pltpu.make_async_copy(
            lengths_hbm.at[pl.ds(pl.multiple_of(safe_row * LANES, LANES), LANES)],
            meta_vmem.at[pl.ds(0, LANES)],
            slice_sems.at[1],
        )
        slots_copy = pltpu.make_async_copy(
            local_idxs_hbm.at[pl.ds(pl.multiple_of(safe_row * k, LANES), k)],
            lidx_vmem.at[pl.ds(0, k)],
            slice_sems.at[2],
        )

        def seg_copy(j):
            seg = s * segs + j
            return pltpu.make_async_copy(
                scores_hbm.at[pl.ds(pl.multiple_of((seg * b + row) * k, LANES), k)],
                slices_vmem.at[pl.ds(j * k, k)],
                slice_sems.at[0],
            )

        @pl.when(active_row)
        def _():
            for j in range(segs):
                seg_copy(j).start()
            rank_copy.start()
            slots_copy.start()
            for j in range(segs):
                seg_copy(j).wait()

        def owner():
            @pl.when(active_row)
            def _():
                rank_copy.wait()
                slots_copy.wait()

            rank = vec_at(meta_vmem, 0)
            own = active_row & (jnp.right_shift(rank, segs.bit_length() - 1) == s)
            # The owner's segment within its slice: read by the emission below
            # through `len_slice_vmem`, as the p = 1 merge reads its rank.
            meta_vmem[pl.ds(0, LANES)] = jnp.broadcast_to(
                jnp.bitwise_and(rank, jnp.int32(segs - 1)), (LANES,)
            )
            return own

        _run_step(
            slices_vmem,
            meta_vmem,
            None,
            None,
            lidx_vmem,
            w=jnp.int32(0),
            row_len=jnp.where(active_row, n, 0),
            col_lo=s * slice_len,
            col_cap=slice_len,
            merge_owner=owner,
        )
        return
    if dcp_merge:
        # Merge rows are full by construction (n = dcp_size * k), so there is
        # nothing to bound: they stream through emit_pipeline.
        assert p == 1 and not return_scores
        if rank_major_dcp:
            _rank_major_merge(local_idxs_hbm)
            return
        # A slice past MAX_SLICE_WORDS only fits in tile memory single-buffered.
        buf_count = 1 if (num_waves == 1 or slice_len > MAX_SLICE_WORDS) else 2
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
        out_specs = (
            pl.BlockSpec(
                (k,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )

        def pipeline_step_merge(scores_vmem, rank_vmem, local_idxs_vmem, out_vmem):
            _run_step(scores_vmem, rank_vmem, out_vmem, None, local_idxs_vmem)

        pltpu.emit_pipeline(
            pipeline_step_merge,
            grid=(num_waves,),
            in_specs=(*in_specs, *out_specs),
            out_specs=out_specs,
        )(scores_hbm, lengths_hbm, local_idxs_hbm, out_hbm)
        return

    def write_empty_row(row, out_base=0):
        """What `_run_step` writes for a row with nothing to select."""

        def fill(i):
            rowbuf_vmem[pl.ds(out_base + i * LANES, LANES)] = jnp.full(
                (LANES,), -1, jnp.int32
            )
            if return_scores:
                keybuf_vmem[pl.ds(out_base + i * LANES, LANES)] = jnp.full(
                    (LANES,), BITS_NEG_INF, jnp.int32
                )

        plsc.parallel_loop(0, k // LANES, unroll=4)(fill)
        if not use_p1_async_out:
            out_dst, keys_dst = out_rows(row)
            pltpu.sync_copy(rowbuf_vmem.at[pl.ds(0, k)], out_dst)
            if return_scores:
                pltpu.sync_copy(keybuf_vmem.at[pl.ds(0, k)], keys_dst)

    # Each row is split over its group's p subcores by its OWN length, not by
    # the width of the score matrix: rows are usually far shorter than
    # max-model-len, and a fixed n / p split leaves one subcore doing a short
    # row while the other p - 1 wait at the barriers. The split is contiguous
    # and in column order, so ties still go to the lowest columns. Each subcore
    # fetches just its part; at p == 1 that is the row's first row_length
    # words. Every subcore copies all the row lengths in once.
    if lengths_vmem is None:
        pltpu.sync_copy(lengths_hbm, meta_vmem)
        lengths_vmem = meta_vmem
    stride = p * slice_len if row_stride is None else row_stride
    _, half = _slice_buffer(num_waves, slice_len)
    # The sampled bound's survivor buffer heads the slice buffer; parts follow.
    part_base = _survivor_words(sampled_bound)

    def wave_info(wave):
        """Row length, busy flag and this subcore's column range."""
        core_first = wave * groups_per_chip + core * groups_per_core
        row_len = jnp.minimum(vec_at(lengths_vmem, core_first + group_id), n)
        if lone:
            # A lone subcore has no barriers to keep in step with, so it skips
            # its own empty rows.
            busy = row_len > 0
        else:
            # The subcores of one SparseCore share barriers, so they skip a
            # wave only together: when none of the core's rows in it has
            # anything to select. Padded token rows are empty, and a large
            # bucket holds thousands of them.
            core_lens = lengths_vmem[pl.ds(core_first, LANES)]
            live = (lane_iota < groups_per_core) & (core_lens > 0)
            busy = plsc.all_reduce_population_count(live)[0] > 0
        part = _cdiv_dyn(jnp.right_shift(row_len + (p - 1), log_p))
        part = jnp.minimum(pl.multiple_of(part * LANES, LANES), slice_len)
        lo = pl.multiple_of(s * part, LANES)
        words = jnp.clip(row_len - lo, 0, part)
        words = pl.multiple_of(_cdiv_dyn(words) * LANES, LANES)
        return row_len, busy, part, lo, words

    def slice_copy(wave, off, lo, words):
        row = wave * groups_per_chip + core * groups_per_core + group_id
        src = pl.multiple_of(row * stride + lo, LANES)
        return pltpu.make_async_copy(
            scores_hbm.at[pl.ds(src, words)],
            slices_vmem.at[pl.ds(pl.multiple_of(part_base + off, LANES), words)],
            slice_sems.at[(off > 0).astype(jnp.int32)],
        )

    def start_fetch(wave, off):
        _, _, _, lo, words = wave_info(wave)

        @pl.when(words > 0)
        def _():
            slice_copy(wave, off, lo, words).start()

    def wait_fetch(wave, off):
        _, _, _, lo, words = wave_info(wave)

        @pl.when(words > 0)
        def _():
            slice_copy(wave, off, lo, words).wait()

    def refetch_part(wave, off, lo, words, landing=None):
        # Waited at once: only the sampled bound's rare fallback refetches. The
        # next part may be landing over this one already (`landing`).
        if landing is not None:
            pl.when(landing[0])(functools.partial(wait_fetch, *landing[1:]))

        @pl.when(words > 0)
        def _():
            cp = slice_copy(wave, off, lo, words)
            cp.start()
            cp.wait()

    def wave_body(wave, off):
        """One wave whose part sits at `off`; returns where the next one goes."""
        off = pl.multiple_of(off, LANES)
        row_len, busy, part, lo, words = wave_info(wave)
        has_next = wave + 1 < waves
        next_words = wave_info(jnp.minimum(wave + 1, waves - 1))[4]
        # Double-buffering is decided per wave from the parts' real lengths,
        # not once from the width n. The buffer is two halves of `half` words
        # (MAX_SLICE_WORDS once n is wide), and `off` says which half holds
        # this wave's part:
        #
        #   both parts <= half:  fetch the next part into the other half,
        #                        `half - off`, now, so its DMA overlaps this
        #                        wave's selection.
        #   either part > half:  a part that long needs the whole buffer, so
        #                        the next part is fetched into 0 only after
        #                        this wave is done, and its DMA is exposed --
        #                        under the sampled bound, once this part is
        #                        compacted (`_run_step`'s `prefetch`).
        #
        # A static double buffer would need two full-width slices, which do
        # not fit tile memory once n > MAX_SLICE_WORDS; that is what used to
        # force p = 2 on 32K-64K-wide rows. Real rows are far shorter than n
        # (GLM-5.2 at 1M over DCP16: 3-7K of 64K words), so nearly every wave
        # takes the first branch. Only parts longer than MAX_SLICE_WORDS
        # (contexts past 512K at DCP16) run single-buffered. Each half has its
        # own DMA semaphore (see `slice_copy`), so overlapping fetches never
        # wait on each other's bytes.
        early = has_next & (words <= half) & (next_words <= half)
        next_off = jnp.where(early, half - off, 0)
        pl.when(early)(functools.partial(start_fetch, wave + 1, next_off))

        @pl.when(words > 0)
        def _():
            slice_copy(wave, off, lo, words).wait()

        part_off = pl.multiple_of(part_base + off, LANES)
        # A part that fills the buffer: the next one is fetched once this one is
        # read, from inside the step under the sampled bound.
        late = has_next & ~early
        fetch_next = functools.partial(start_fetch, wave + 1, next_off)
        step_kw = {}
        if sampled_bound:

            def view(survivors):
                start = pl.multiple_of(jnp.where(survivors, 0, part_off), LANES)
                return slices_vmem.at[pl.ds(start, slice_len)]

            step_kw = dict(
                refetch=functools.partial(
                    refetch_part, wave, off, lo, words, (late, wave + 1, next_off)
                ),
                view=view,
                prefetch=lambda: pl.when(late)(fetch_next),
            )
        pl.when(busy)(
            functools.partial(
                _run_step,
                slices_vmem.at[pl.ds(part_off, slice_len)],
                None,
                w=wave,
                row_len=row_len,
                col_lo=lo,
                col_cap=part,
                **step_kw,
            )
        )
        if write_empty:
            row = wave * groups_per_chip + core * groups_per_core + group_id
            pl.when(~busy & (row < b) & (s == 0))(
                functools.partial(write_empty_row, row)
            )
        # Under the sampled bound a busy step starts the next fetch itself (after
        # the compaction, or after its last read when unfiltered or falling back,
        # once the refetch has waited the first start); only an idle wave does here.
        fetch_after_step = (late & ~busy) if sampled_bound else late
        pl.when(fetch_after_step)(fetch_next)
        return next_off

    if use_p1_async_out:

        def out_copies(oslot, r):
            ob = (
                pl.multiple_of(oslot * out_stride, LANES)
                if num_waves > 1
                else jnp.int32(0)
            )
            out_dst, keys_dst = out_rows(r)
            sem_base = 2 * oslot if num_waves > 1 else jnp.int32(0)
            cps = [
                pltpu.make_async_copy(
                    rowbuf_vmem.at[pl.ds(ob, k)], out_dst, out_sems.at[sem_base]
                )
            ]
            if return_scores:
                cps.append(
                    pltpu.make_async_copy(
                        keybuf_vmem.at[pl.ds(ob, k)],
                        keys_dst,
                        out_sems.at[sem_base + 1],
                    )
                )
            return cps

        def wave_body_async(wave, carry):
            off, pend_r0, pend_r1 = carry
            off = pl.multiple_of(off, LANES)
            row_len, busy, part, lo, words = wave_info(wave)
            has_next = wave + 1 < num_waves
            next_words = wave_info(jnp.minimum(wave + 1, num_waves - 1))[4]
            early = has_next & (words <= half) & (next_words <= half)
            next_off = jnp.where(early, half - off, 0)
            pl.when(early)(functools.partial(start_fetch, wave + 1, next_off))

            @pl.when(words > 0)
            def _():
                slice_copy(wave, off, lo, words).wait()

            oslot = (
                jnp.bitwise_and(wave, jnp.int32(1)) if num_waves > 1 else jnp.int32(0)
            )
            out_base = (
                pl.multiple_of(oslot * out_stride, LANES)
                if num_waves > 1
                else jnp.int32(0)
            )
            row = wave * groups_per_chip + core * groups_per_core + group_id
            will_write = busy | (jnp.bool_(write_empty) & (row < b))
            pend_r = (
                jnp.where(oslot == 0, pend_r0, pend_r1) if num_waves > 1 else pend_r0
            )

            if num_waves > 1:

                @pl.when(will_write & (pend_r >= 0))
                def _():
                    for cp in out_copies(oslot, pend_r):
                        cp.wait()

            pl.when(busy)(
                functools.partial(
                    _run_step,
                    slices_vmem.at[pl.ds(off, slice_len)],
                    None,
                    w=wave,
                    row_len=row_len,
                    col_lo=lo,
                    col_cap=part,
                    out_base=out_base,
                )
            )
            if write_empty:
                pl.when(~busy & (row < b))(
                    functools.partial(write_empty_row, row, out_base)
                )

            @pl.when(will_write)
            def _():
                for cp in out_copies(oslot, row):
                    cp.start()

            new_pend = jnp.where(will_write, row, pend_r)
            pend_r0 = (
                jnp.where(oslot == 0, new_pend, pend_r0) if num_waves > 1 else new_pend
            )
            pend_r1 = (
                jnp.where(oslot == 1, new_pend, pend_r1) if num_waves > 1 else pend_r1
            )
            pl.when(has_next & ~early)(
                functools.partial(start_fetch, wave + 1, next_off)
            )
            return next_off, pend_r0, pend_r1

        start_fetch(jnp.int32(0), jnp.int32(0))
        _, pend_r0, pend_r1 = lax.fori_loop(
            0,
            num_waves,
            wave_body_async,
            (jnp.int32(0), jnp.int32(-1), jnp.int32(-1)),
        )

        @pl.when(pend_r0 >= 0)
        def _():
            for cp in out_copies(jnp.int32(0), pend_r0):
                cp.wait()

        if num_waves > 1:

            @pl.when(pend_r1 >= 0)
            def _():
                for cp in out_copies(jnp.int32(1), pend_r1):
                    cp.wait()

        return

    start_fetch(jnp.int32(0), jnp.int32(0))
    lax.fori_loop(0, waves, wave_body, jnp.int32(0))


def _one_subcore_when_rows_fit(
    scores_hbm,
    lengths_hbm,
    *refs,
    num_rows: int,
    capacity: int,
    one_subcore,
    split,
):
    """Runs the P = 1 body `one_subcore` when no row of the call is longer
    than `capacity` words, and the P > 1 body `split` otherwise.

    The row lengths land in the last scratch buffer, which both bodies read
    instead of copying them again. Every subcore counts the same lengths, so
    all of them take the same body and the split body's barriers still pair.
    """
    *refs, lengths_vmem = refs
    pltpu.sync_copy(lengths_hbm, lengths_vmem)

    def count_long_rows(i, count):
        lengths = lengths_vmem[pl.ds(i * LANES, LANES)]
        return count + plsc.all_reduce_population_count(lengths > capacity)[0]

    long_rows = plsc.parallel_loop(0, num_rows // LANES, unroll=2, carry=jnp.int32(0))(
        # pyrefly: ignore[bad-argument-type]
        count_long_rows
    )  # pytype: disable=bad-argument-type

    def run(body):
        body(scores_hbm, lengths_hbm, *refs, lengths_vmem=lengths_vmem)

    pl.when(long_rows == 0)(functools.partial(run, one_subcore))
    pl.when(long_rows > 0)(functools.partial(run, split))


def _p_from_longest_row(
    scores_hbm,
    lengths_hbm,
    *refs,
    n: int,
    p: int,
    p_max: int,
    one_subcore_capacity: int,
    p_split: int,
    one_subcore,
    split,
):
    """Runs the P = 1 body `one_subcore` (None when ``p > 1``) or the
    cooperative body `split` at a runtime P: the smallest power of two in
    [p, p_max] whose parts of the call's longest row fit a subcore
    (`_runtime_log_p`).

    The row lengths land in the last scratch buffer, zero past the call's
    rows, and the body reads them instead of copying them again. Every subcore
    finds the same longest row, so all of them take the same body and P, and
    the cooperative barriers still pair. The kernel holds both bodies and runs
    one: P = 1 is the lone subcore's own code, whose DMAs no barrier or peer
    exchange makes conditional.
    """
    *refs, lengths_vmem = refs
    rows_words = lengths_hbm.shape[0]
    pltpu.sync_copy(lengths_hbm, lengths_vmem.at[pl.ds(0, rows_words)])

    def zero_rest(i):
        lengths_vmem[pl.ds(rows_words + i * LANES, LANES)] = jnp.zeros(
            (LANES,), jnp.int32
        )

    plsc.parallel_loop(0, (lengths_vmem.shape[0] - rows_words) // LANES)(zero_rest)

    def row_max(i, longest):
        return jnp.maximum(longest, lengths_vmem[pl.ds(i * LANES, LANES)])

    longest = plsc.parallel_loop(
        0, rows_words // LANES, carry=jnp.zeros((LANES,), jnp.int32)
    )(row_max)  # pytype: disable=bad-argument-type
    longest = jnp.minimum(jnp.max(longest), n)
    log_p = _runtime_log_p(
        longest,
        p=p,
        p_max=p_max,
        one_subcore_capacity=one_subcore_capacity,
        p_split=p_split,
    )

    def run(body, **kwargs):
        body(scores_hbm, lengths_hbm, *refs, lengths_vmem=lengths_vmem, **kwargs)

    if one_subcore is not None:
        pl.when(log_p == 0)(functools.partial(run, one_subcore))
    pl.when(log_p > 0)(functools.partial(run, split, p=jnp.left_shift(1, log_p)))


# (b, n, p) shapes on which TPU_SC_TOPK_COOP_V2 is proven bitwise on hardware:
# the DCP8 single-wave local top-k buckets (b <= 16, n = 1M / 8), and the a2a
# merge's stage 2 across 16-aligned buckets T = 48..128 (b = T / 8, n = 8 * 2048).
COOP_V2_TESTED_SHAPES = frozenset(
    {
        (4, 131072, 8),
        (6, 131072, 4),
        (8, 131072, 4),
        (10, 131072, 2),
        (12, 131072, 2),
        (14, 131072, 2),
        (16, 131072, 2),
        (6, 16384, 4),
        (8, 16384, 4),
        (10, 16384, 2),
        (12, 16384, 2),
        (14, 16384, 2),
        (16, 16384, 2),
    }
)


def _survivor_words(sampled_bound: bool) -> int:
    """Words of the sampled bound's survivor buffer, at the head of the slice
    buffer (FILTER_CAP keys and the 16-lane tail slack of the compaction)."""
    return FILTER_CAP + 2 * LANES if sampled_bound else 0


def _slice_buffer(num_waves: int, slice_len: int) -> tuple[int, int]:
    """(words, half) of a subcore's slice buffer on the wave loop.

    Two halves of up to MAX_SLICE_WORDS let a part that fits one be fetched
    while the previous wave's part is selected; a part up to the whole buffer
    still fits, single-buffered. One wave needs no second half.
    """
    if num_waves == 1:
        return slice_len, slice_len
    half = min(slice_len, MAX_SLICE_WORDS)
    return max(2 * half, slice_len), half


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n]
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    local_idxs: jax.Array | None = None,  # i32[b, k]
    p: int = 1,
    p_max: int | None = None,
    write_empty: bool = True,
    return_scores: bool = True,
    scheduling_group_id: int | None = None,
    rank_major_dcp: int = 0,
    coop_v2: bool = False,
    one_subcore_capacity: int = 0,
    sampled_bound: bool = False,
    out_rows: int = 0,
    row_offset: int = 0,
    out: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Single-stage SparseCore top-k on 32 subcores.

    When ``p == 1``, each subcore processes a full row independently.
    When ``p > 1``, groups of ``p`` subcores on the same SparseCore cooperatively
    process a row using a shared global histogram in ``VMEM_SHARED``.

    ``scores`` may be f32 or the same values already bitcast to i32; the kernel
    compares raw bits either way.

    ``rank_major_dcp`` (DCP merge only, ``b <= 32``): ``scores`` is the flat
    rank-major candidate all-gather ``i32[dcp * b * k]`` -- every row's list
    from rank 0, then from rank 1, ... -- rather than ``[b, dcp * k]``. Each
    subcore fetches its own row's ``dcp`` pieces, so the scores and
    ``local_idxs`` are neither padded to 32 rows nor relaid out from 2-D tiles,
    and only ``b * k`` slots are written. Same row contents, same output.

    ``one_subcore_capacity`` (``p > 1``, no ``local_idxs``; see
    `_one_subcore_capacity`): the SparseCore call also holds the ``p == 1``
    body, with a slice buffer of that many words per subcore and rows still
    ``p * slice_len`` words apart, and runs it when no row is longer than the
    capacity. Same output.

    ``p_max`` (TPU_SC_TOPK_RUNTIME_P; wave loop only, above ``p`` or the P = 1
    of ``one_subcore_capacity``): the kernel picks P in ``[p, p_max]`` from its
    longest row (`_p_from_longest_row`). Rows are read at stride ``n``, so the
    scores need no padding, and go whole into a ``(b, k)`` output when ``k``
    fills 128-lane tiles. ``one_subcore_capacity`` then puts P = 1 below the
    range (`_runtime_log_p`). Same output.

    ``out_rows`` (> 0): the rows go to rows ``[row_offset, row_offset + b)``
    of an ``(out_rows, k)`` result, written by the SparseCore in place: into
    ``out`` (consumed: aliased into the call where XLA can; its other rows
    are kept), or, without ``out``, into a
    new array whose other rows are left unwritten. A chunked caller fills one
    array this way instead of concatenating per-chunk outputs.
    """
    if out_rows and (
        return_scores or local_idxs is not None or rank_major_dcp or k % 128
    ):
        raise ValueError("out_rows needs plain index rows of whole 128-lane tiles")
    in_place = out is not None
    if in_place and out.shape != (out_rows, k):
        raise ValueError(f"out {out.shape} is not ({out_rows}, {k})")
    if rank_major_dcp:
        if local_idxs is None or p != 1 or scores.ndim != 1:
            raise ValueError("rank_major_dcp needs a flat DCP merge at p = 1")
        b = local_idxs.shape[0]
        n = rank_major_dcp * k
        if scores.shape != (rank_major_dcp * b * k,) or not rank_major_merge_fits(b):
            raise ValueError(
                f"rank_major_dcp={rank_major_dcp}: scores {scores.shape} for"
                f" {b} rows of k={k}"
            )
    else:
        b, n = scores.shape
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    words = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    )
    range_call = p_max is not None
    p_lo = 1 if one_subcore_capacity else p
    if range_call:
        if local_idxs is not None or rank_major_dcp or not p_lo < p_max <= 16:
            raise ValueError(
                f"p_max={p_max} needs the wave loop and a P range above {p_lo}"
            )
        # Sized for every P the kernel may pick: the most waves come at p_max,
        # the longest part at p_lo, unless the longest row forces P up.
        groups_per_chip = 32 // p_max
        slice_len = min(
            _align_to(n // p_lo, LANES),
            max(2 * MAX_SLICE_WORDS, _align_to(n // p_max, LANES)),
        )
    else:
        groups_per_chip = 32 // p
        slice_len = _align_to(n // p, LANES)
    num_waves = _cdiv(b, groups_per_chip)
    # The rank-major merge fetches only its b rows: nothing is padded.
    padded_b = b if rank_major_dcp else num_waves * groups_per_chip
    pad_b = padded_b - b
    pad_n = slice_len * p - n
    if out_rows and (pad_b or not 0 <= row_offset <= out_rows - b):
        raise ValueError(
            f"{b} rows (padded to {padded_b}) at {row_offset} do not fit"
            f" {out_rows} output rows"
        )
    # A range call reads its rows at stride n, just their valid prefix.
    if not (rank_major_dcp or range_call) and (pad_b > 0 or pad_n > 0):
        words = jnp.pad(words, ((0, pad_b), (0, pad_n)))

    one_subcore_waves = _cdiv(b, 32)
    length_rows = one_subcore_waves * 32 if one_subcore_capacity else padded_b
    wave_loop = local_idxs is None
    if range_call:
        # The lengths only round up to whole vectors: the kernel zeroes the
        # words past them itself.
        lengths_in = row_lengths.astype(jnp.int32)
        if b % LANES:
            lengths_in = jnp.pad(lengths_in, (0, LANES - b % LANES))
    else:
        lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, length_rows - b))
        if wave_loop:
            # One flat copy, padded for the 16-lane reads at its end.
            lengths_in = jnp.pad(lengths, (0, LANES))
        else:
            lengths_in = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1))).reshape(-1)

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
    # A range call writes whole rows into (b, k) when k fills 128-lane tiles,
    # with no TensorCore relayout after the call.
    rows_2d = out_rows > 0 or (range_call and k % 128 == 0)
    slot_type = jax.ShapeDtypeStruct(
        (out_rows or b, k) if rows_2d else (padded_b * k,), jnp.int32
    )
    out_type = (slot_type, slot_type if return_scores else None)

    # TPU_SC_TOPK_COOP_V2's gather (see `_topk_body`): "shared" at p >= 4 needs
    # an offset list; "async" at p == 2 a peer buffer per subcore of the group.
    # Single-wave calls only (b * p <= 32: the decode buckets, T <= 16 at the
    # DCP8 per-rank width); multi-wave calls (mixed / prefill chunks) keep the
    # default path.
    # P = 16 (b <= 2 rows at this width) is excluded: that configuration hung the
    # device on hardware (tests/kernels/test_sc_topk_coop_v2.py, b = 1) and no
    # decode bucket reaches it at DCP8 (T >= 4 -> P <= 8).
    # Safety net: engage only on (b, n, p) shapes this path has run bitwise on
    # hardware (tests/kernels/test_sc_topk_coop_v2.py); every other shape keeps
    # the default path.
    coop_v2 = (
        coop_v2
        and not range_call
        and 1 < p <= 8
        and wave_loop
        and num_waves == 1
        and (b, n, p) in COOP_V2_TESTED_SHAPES
    )
    shared_gather = coop_v2 and p >= 4
    async_gather = coop_v2 and p < 4
    peer_n = p if async_gather else 1
    slice_words = _slice_buffer(num_waves, slice_len)[0]
    if range_call:
        # P = 1, when the range starts there, has its own waves.
        has_p1_wave = p_lo == 1
        p1_multi_wave = has_p1_wave and one_subcore_waves >= 2
    else:
        if one_subcore_capacity:
            slice_words = max(
                slice_words, _slice_buffer(one_subcore_waves, one_subcore_capacity)[0]
            )
        has_p1_wave = wave_loop and (p == 1 or one_subcore_capacity > 0)
        p1_multi_wave = (p == 1 and num_waves >= 2) or (
            one_subcore_capacity > 0 and one_subcore_waves >= 2
        )
    # Peer buffers for the largest P the kernel may run.
    p_top = p_max if range_call else p
    # Single-subcore wave-loop wins:
    # - `p1_async_out`: fused single-pass histogram scan_and_find + concurrent
    #   async idx/score output DMAs (double-buffered across waves when
    #   `p1_multi_wave`, zero extra VMEM when single-wave).
    # - `p1_compact_cap`: compact surviving candidates after L0/L1 into an
    #   8192-entry VMEM buffer on multi-wave rows (b > 32, n >= 8192), cutting
    #   L2/L3/emit scans with bit-identical left-to-right tie order.
    p1_async_out = has_p1_wave and slice_words <= 2 * MAX_SLICE_WORDS
    out_buf_mult = 2 if (p1_async_out and p1_multi_wave) else 1
    p1_compact_cap = (
        8192
        if (
            has_p1_wave
            and p1_multi_wave
            and slice_words <= 2 * MAX_SLICE_WORDS
            and n >= 8192
        )
        else 0
    )
    # The cooperative body of a range call; its P = 1 body has its own compaction.
    sampled_bound = sampled_bound and range_call
    scratch_types = (
        pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
        pltpu.VMEM((out_buf_mult * (k + LANES),), jnp.int32),  # rowbuf_vmem
        pltpu.VMEM((out_buf_mult * (k + LANES),), jnp.int32)
        if return_scores
        else None,  # keybuf_vmem
        pltpu.VMEM((p_top * NUM_BUCKETS + LANES,), jnp.int32)
        if p_top > 1
        else None,  # peer_hist_vmem
        pltpu.VMEM((peer_n * (k + LANES),), jnp.int32)
        if p_top > 1
        else None,  # peer_idx_vmem
        pltpu.VMEM((peer_n * (k + LANES),), jnp.int32)
        if (p_top > 1 and return_scores)
        else None,  # peer_key_vmem
        # sampled_bound's fallback exchange takes a third slot.
        pltpu.VMEM_SHARED(
            ((3 if sampled_bound else 2) * sc.num_subcores * NUM_BUCKETS,), jnp.int32
        )
        if p_top > 1
        else None,  # shared_hist_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * LANES,), jnp.int32)
        if p_top > 1
        else None,  # shared_counts_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if p_top > 1
        else None,  # shared_idx_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if (p_top > 1 and return_scores)
        else None,  # shared_key_vmem
        pltpu.VMEM((padded_b + LANES,), jnp.int32)
        if wave_loop and not (one_subcore_capacity or range_call)
        else None,  # meta_vmem
        pltpu.VMEM((_survivor_words(sampled_bound) + slice_words,), jnp.int32)
        if wave_loop
        else None,  # slices_vmem
        pltpu.SemaphoreType.DMA((2,)) if wave_loop else None,  # slice_sems
        pltpu.SemaphoreType.DMA((2 * p,)) if coop_v2 else None,  # gather_sems
        pltpu.VMEM((k + LANES,), jnp.int32) if shared_gather else None,  # oidx_vmem
    )
    if rank_major_dcp:
        scratch_types = (
            *scratch_types[:-5],
            pltpu.VMEM((LANES,), jnp.int32),  # meta_vmem: this row's rank
            pltpu.VMEM((slice_len,), jnp.int32),  # slices_vmem: the row
            pltpu.SemaphoreType.DMA((2,)),  # slice_sems: [scores, rank + slots]
            None,  # gather_sems
            None,  # oidx_vmem
            pltpu.VMEM((k,), jnp.int32),  # lidx_vmem: this row's local idxs
        )
    elif p1_compact_cap > 0 or p1_async_out or sampled_bound:
        scratch_types = (
            *scratch_types,
            None,  # lidx_vmem
            pltpu.VMEM((p1_compact_cap + 2 * LANES,), jnp.int32)
            if p1_compact_cap > 0
            else None,  # cand_key_vmem
            pltpu.VMEM(
                (max(p1_compact_cap, FILTER_CAP if sampled_bound else 0) + 2 * LANES,),
                jnp.int32,
            )
            if p1_compact_cap > 0 or sampled_bound
            else None,  # cand_col_vmem
            pltpu.SemaphoreType.DMA((4,)) if p1_async_out else None,  # out_sems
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
        rank_major_dcp=rank_major_dcp,
        coop_v2=coop_v2,
        p1_compact_cap=p1_compact_cap if p == 1 else 0,
    )
    if local_idxs is not None:
        orig_body = body_fn

        def body_fn(scores, lengths, idx, *rest):
            return orig_body(scores, lengths, *rest, local_idxs_hbm=idx)

    name = f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}{'_v2' if coop_v2 else ''}"
    if range_call:
        common = dict(
            b=b,
            n=n,
            k=k,
            slice_len=slice_len,
            write_empty=write_empty,
            return_scores=return_scores,
            row_stride=n,
        )
        # The row lengths, zero up to the most rows any P's waves cover.
        scratch_types = (
            *scratch_types,
            pltpu.VMEM(
                (_align_to(_align_to(b, 32 // p_lo), LANES) + LANES,), jnp.int32
            ),
        )
        body_fn = functools.partial(
            _p_from_longest_row,
            n=n,
            p=p_lo,
            p_max=p_max,
            one_subcore_capacity=one_subcore_capacity,
            p_split=p,
            one_subcore=functools.partial(
                _topk_body,
                p=1,
                num_waves=one_subcore_waves,
                p1_compact_cap=p1_compact_cap,
                **common,
            )
            if p_lo == 1
            else None,
            split=functools.partial(
                _topk_body, num_waves=num_waves, sampled_bound=sampled_bound, **common
            ),
        )
        name = f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}to{p_max}" + (
            f"_p1upto{one_subcore_capacity}" if one_subcore_capacity else ""
        )
    elif one_subcore_capacity:
        scratch_types = (
            *scratch_types,
            pltpu.VMEM((length_rows + LANES,), jnp.int32),  # the row lengths
        )
        body_fn = functools.partial(
            _one_subcore_when_rows_fit,
            num_rows=length_rows,
            capacity=one_subcore_capacity,
            one_subcore=functools.partial(
                _topk_body,
                b=b,
                n=n,
                k=k,
                p=1,
                slice_len=one_subcore_capacity,
                num_waves=one_subcore_waves,
                write_empty=write_empty,
                return_scores=return_scores,
                row_stride=p * slice_len,
                p1_compact_cap=p1_compact_cap,
            ),
            split=body_fn,
        )
        name += f"_p1upto{one_subcore_capacity}"

    operands = (words.reshape(-1), lengths_in, *extra_inputs)
    if out_rows:
        if in_place:
            operands = (*operands, jax.new_ref(out))
            out_type = ()
        whole_body = body_fn

        def body_fn(scores, lengths, rows_out, *rest):
            # The body writes rows 0..b-1 of the (b, k) window it is handed. An
            # aliased `out` arrives as an input, so no keys output follows it.
            keys = (None,) if in_place else ()
            window = rows_out.at[pl.ds(row_offset, b)]
            return whole_body(scores, lengths, window, *keys, *rest)

    # TPU_SC_TOPK_COST_BYTES: a cost hint for XLA's latency-hiding scheduler on
    # decode-sized calls (b <= 32), which otherwise sizes the SparseCore call's
    # window far below its ~10 us and leaves independent TensorCore work (q_b)
    # outside it. Scheduling only; same values.
    cost_bytes = envs.TPU_SC_TOPK_COST_BYTES
    cost = (
        pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=cost_bytes)
        if cost_bytes > 0 and b <= 32
        else None
    )
    out = pl.kernel(
        body_fn,
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        cost_estimate=cost,
        name=name,
    )(*operands)
    if in_place:
        out = (jax.freeze(operands[-1]), None)
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    # pl.kernel and set_xla_metadata are untyped upstream; both return the
    # out_type pytree here.
    slots, keys = cast(tuple[jax.Array, jax.Array | None], out)
    if rows_2d:
        if return_scores:
            assert keys is not None
            return slots, keys
        return slots
    slots_2d = slots.reshape(padded_b, k)[:b]
    if return_scores:
        assert keys is not None
        keys_2d = keys.reshape(padded_b, k)[:b]
        return slots_2d, keys_2d
    return slots_2d


def rank_major_merge_fits(b: int) -> bool:
    """Whether `sparsecore_topk_dcp_merge` takes ``rank_major`` scores for
    ``b`` rows: one wave of the 32 P = 1 subcores, ``b <= 32``. Wider calls
    keep the pipelined, double-buffered row read (``b > 32``)."""
    return b <= 32


def _pick_partition(b: int, n: int, k: int) -> int:
    """Picks the power-of-two partition factor P (1..16) per row to maximize

    subcore utilization across subcores while fitting in VMEM and VMEM_SHARED.
    """
    # A cooperative group must fit on one SparseCore's 16 subcores. A subcore
    # holds its part of a row in up to two MAX_SLICE_WORDS buffers, which one
    # part may fill alone (single-buffered): fewer subcores per row means more
    # rows per wave, and every cooperative wave pays a fixed synchronization
    # cost. That holds down to p == 1, which has no synchronization at all.
    p_min = min(16, _cdiv(n, 2 * MAX_SLICE_WORDS))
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


def _batch_partition(b: int, n: int, k: int) -> int:
    """The power-of-two partition factor P that spreads b rows over all 32
    subcores (1 from 32 rows), while the parts of an n-word row stay >= k.

    The bottom of the range a TPU_SC_TOPK_RUNTIME_P kernel picks P from;
    `_pick_partition` is its top.
    """
    max_p = min(16, 32 // b) if b < 32 else 1
    p = 1
    while p * 2 <= max_p:
        next_np = n // (p * 2)
        if next_np >= k and next_np >= LANES and (n % (p * 2)) == 0:
            p *= 2
        else:
            break
    return p


def _one_subcore_capacity(
    b: int, n: int, k: int, capacity: int, runtime_p: bool = False
) -> int:
    """``capacity`` when `_pick_partition` splits rows of width ``n`` over
    P > 1 subcores but would run rows of ``capacity`` words at P = 1, else 0.

    The width follows max-model-len, and real rows are usually far shorter,
    so such a call can take the P = 1 body whenever its rows fit. A lone
    subcore holds up to 2 * MAX_SLICE_WORDS words; calls of 16 rows or fewer
    split even short rows, to keep all 32 subcores busy.

    With ``runtime_p`` the kernel already runs P = 1 whenever its longest row
    fits a lone subcore if its P range starts at 1 (`_batch_partition`, 17
    rows or more), so only a range starting above 1 takes the capacity.
    """
    if capacity % LANES or not 0 <= capacity <= 2 * MAX_SLICE_WORDS:
        raise ValueError(
            f"one-subcore capacity {capacity} must be a multiple of {LANES}"
            f" from 0 to {2 * MAX_SLICE_WORDS}"
        )
    split = _batch_partition(b, n, k) if runtime_p else _pick_partition(b, n, k)
    if capacity == 0 or split == 1:
        return 0
    return capacity if _pick_partition(b, capacity, k) == 1 else 0


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "write_empty_rows",
        "scheduling_group_id",
        "return_scores",
        "coop_v2",
        "one_subcore_capacity",
        "runtime_p",
        "sampled_bound",
        "out_rows",
        "row_offset",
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
    coop_v2: bool | None = None,
    one_subcore_capacity: int | None = None,
    runtime_p: bool | None = None,
    sampled_bound: bool | None = None,
    out_rows: int = 0,
    row_offset: int = 0,
    out: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:  # i32[b, k] or (i32[b, k], i32[b, k])
    """Exact top-k indices per row, unsorted, -1 suffix-padded.

    ``out_rows`` / ``row_offset`` / ``out``: write the rows into rows
    ``[row_offset, row_offset + b)`` of an ``(out_rows, k)`` array instead of
    returning ``(b, k)`` (`_sc_topk_direct`). Same rows.

    ``coop_v2`` (None reads ``TPU_SC_TOPK_COOP_V2``): at ``p > 1``, the level
    loop and the gather described in the module docstring. Bitwise identical.

    ``one_subcore_capacity`` (None reads ``TPU_SC_TOPK_ONE_SUBCORE_CAPACITY``,
    0 is off): a call whose width splits every row over ``p > 1`` subcores
    runs one subcore per row whenever no row is longer than this many words
    (`_one_subcore_capacity`). Bitwise identical.

    ``runtime_p`` (None reads ``TPU_SC_TOPK_RUNTIME_P``): a call whose P may
    range over [`_batch_partition`, `_pick_partition`] picks it from its
    longest row instead of running every row at the top of the range, and
    writes its rows in place (`_sc_topk_direct`'s ``p_max``). Bitwise
    identical.

    ``sampled_bound`` (None reads ``TPU_SC_TOPK_SAMPLED_BOUND``): a call that
    picks P at run time selects at P > 1 on the keys at or above a bound
    sampled from each row (module docstring, 8). Bitwise identical.

    When ``p > 1`` (for ``b < 32`` or ``n > 64K``), subcores on the same
    SparseCore cooperatively compute a global histogram in ``VMEM_SHARED`` to
    find the exact global threshold in a single stage without writing intermediate
    candidates back to HBM.

    ``scores`` may be f32 or i32 holding those f32 bits; the comparison is on
    raw bits either way.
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

    if coop_v2 is None:
        coop_v2 = envs.TPU_SC_TOPK_COOP_V2
    if one_subcore_capacity is None:
        one_subcore_capacity = envs.TPU_SC_TOPK_ONE_SUBCORE_CAPACITY
    if runtime_p is None:
        runtime_p = envs.TPU_SC_TOPK_RUNTIME_P
    if sampled_bound is None:
        sampled_bound = envs.TPU_SC_TOPK_SAMPLED_BOUND
    p = _pick_partition(b, n, k)
    if runtime_p:
        p_lo = _batch_partition(b, n, k)
        capacity = _one_subcore_capacity(b, n, k, one_subcore_capacity, runtime_p=True)
        if p_lo < p or capacity:
            return _sc_topk_direct(
                scores,
                k,
                row_lengths,
                p=p_lo,
                p_max=p,
                write_empty=write_empty_rows,
                return_scores=return_scores,
                scheduling_group_id=scheduling_group_id,
                coop_v2=coop_v2,
                one_subcore_capacity=capacity,
                sampled_bound=sampled_bound,
                out_rows=out_rows,
                row_offset=row_offset,
                out=out,
            )
    return _sc_topk_direct(
        scores,
        k,
        row_lengths,
        p=p,
        write_empty=write_empty_rows,
        return_scores=return_scores,
        scheduling_group_id=scheduling_group_id,
        coop_v2=coop_v2,
        one_subcore_capacity=_one_subcore_capacity(b, n, k, one_subcore_capacity),
        out_rows=out_rows,
        row_offset=row_offset,
        out=out,
    )


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "scheduling_group_id", "rank_major"),
)
def sparsecore_topk_dcp_merge(
    scores: jax.Array,  # [b, dcp_size * k], or [dcp_size * b * k] if rank_major
    local_idxs: jax.Array,  # i32[b, k]
    k: int,
    *,
    dcp_rank: jax.Array,  # i32[]
    dcp_size: int,
    scheduling_group_id: int | None = None,
    rank_major: bool = False,
) -> jax.Array:  # i32[b, k]
    """Fused global top-k threshold selection, owner filter, and prefix compact.

    ``rank_major`` (``rank_major_merge_fits(b)``): ``scores`` is the flat
    candidate all-gather of each rank's ``[b * k]`` list, ``scores[r * b * k +
    t * k + j] == scores_2d[t, r * k + j]``. The kernel reads the rows in place,
    with no 32-row pad and no 2-D relayout of the scores or ``local_idxs``.
    Same result.
    """
    b = local_idxs.shape[0]
    want = (dcp_size * b * k,) if rank_major else (b, dcp_size * k)
    if scores.shape != want or local_idxs.shape != (b, k):
        raise ValueError(
            f"Expected scores {want} and local_idxs {(b, k)}, got"
            f" {scores.shape} and {local_idxs.shape}"
        )
    if rank_major and not rank_major_merge_fits(b):
        raise ValueError(f"rank_major merge needs b <= 32, got {b}")
    # T <= 16 (one wave of p >= 2 subcores per row); T > 16 stays below.
    if rank_major and envs.TPU_SC_TOPK_COOP_MERGE and coop_merge_fits(b, dcp_size, k):
        # pyrefly: ignore[missing-attribute]
        return sparsecore_topk_dcp_merge_coop.__wrapped__(
            scores,
            local_idxs,
            k,
            dcp_rank=dcp_rank,
            dcp_size=dcp_size,
            scheduling_group_id=scheduling_group_id,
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
        rank_major_dcp=dcp_size if rank_major else 0,
    )
    assert isinstance(out, jax.Array)
    return out


def coop_merge_fits(b: int, dcp_size: int, k: int) -> bool:
    """Whether `sparsecore_topk_dcp_merge_coop` takes this merge: one wave of
    ``p = min(dcp_size, 32 // b)`` subcores per row with ``p >= 2`` (so
    ``b <= 16``), ``p`` dividing ``dcp_size``, both powers of two."""
    if b < 1 or b > 16 or k % LANES or dcp_size < 2 or dcp_size & (dcp_size - 1):
        return False
    return dcp_size % min(dcp_size, 32 // b) == 0


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "scheduling_group_id"),
)
def sparsecore_topk_dcp_merge_coop(
    # i32[dcp_size * b * k] (or f32 bits), rank-major flat all-gather
    scores: jax.Array,
    local_idxs: jax.Array,  # i32[b, k]
    k: int,
    *,
    dcp_rank: jax.Array,  # i32[]
    dcp_size: int,
    scheduling_group_id: int | None = None,
) -> jax.Array:  # i32[b, k]
    """`sparsecore_topk.sparsecore_topk_dcp_merge(rank_major=True)` with each row
    split over ``p = min(dcp_size, 32 // b)`` subcores by rank segment instead of
    one subcore per row (``TPU_SC_TOPK_COOP_MERGE``; ``coop_merge_fits``).

    Subcore s of a row's group holds rank segments ``[s * S, (s + 1) * S)``
    (``S = dcp_size / p``) and the group runs the cooperative radix select of
    `sparsecore_topk`'s ``p > 1`` path over the row's ``dcp_size * k`` scores;
    only the subcore holding ``dcp_rank``'s segment emits (ties before it: the
    peers' tie counts plus its own earlier segments'), and it writes the row
    itself. Same output, bit for bit: this rank's winners in its own slot
    order, resolved through ``local_idxs``, ``-1`` suffix-padded.
    """
    b = local_idxs.shape[0]
    if scores.shape != (dcp_size * b * k,) or local_idxs.shape != (b, k):
        raise ValueError(
            f"Expected scores {(dcp_size * b * k,)} and local_idxs {(b, k)}, got"
            f" {scores.shape} and {local_idxs.shape}"
        )
    if not coop_merge_fits(b, dcp_size, k):
        raise ValueError(
            "coop merge needs b <= 16 and a power-of-two dcp_size; "
            f"got {b=}, {dcp_size=}"
        )
    p = min(dcp_size, 32 // b)
    n = dcp_size * k
    slice_len = (dcp_size // p) * k
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")
    ranks = jnp.full((b,), jnp.reshape(dcp_rank.astype(jnp.int32), ()), jnp.int32)
    lengths_in = jnp.pad(ranks[:, None], ((0, 0), (0, LANES - 1))).reshape(-1)
    words = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    scratch_types = (
        pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
        pltpu.VMEM((k + LANES,), jnp.int32),  # rowbuf_vmem
        None,  # keybuf_vmem
        pltpu.VMEM((p * NUM_BUCKETS + LANES,), jnp.int32),  # peer_hist_vmem
        None,  # peer_idx_vmem
        None,  # peer_key_vmem
        pltpu.VMEM_SHARED(
            (2 * sc.num_subcores * NUM_BUCKETS,), jnp.int32
        ),  # shared_hist
        None,  # shared_counts_vmem
        None,  # shared_idx_vmem
        None,  # shared_key_vmem
        pltpu.VMEM(
            (2 * LANES,), jnp.int32
        ),  # meta_vmem: rank, then the owner's segment
        pltpu.VMEM((slice_len + LANES,), jnp.int32),  # slices_vmem
        pltpu.SemaphoreType.DMA((3,)),  # slice_sems: [segments, rank, local slots]
        None,  # gather_sems
        None,  # oidx_vmem
        pltpu.VMEM((k + LANES,), jnp.int32),  # lidx_vmem
    )
    body = functools.partial(
        _topk_body,
        b=b,
        n=n,
        k=k,
        p=p,
        slice_len=slice_len,
        num_waves=1,
        write_empty=True,
        return_scores=False,
        merge_coop_dcp=dcp_size,
    )

    def body_fn(scores_hbm, lengths_hbm, idx_hbm, out_hbm, *rest):
        return body(
            scores_hbm, lengths_hbm, out_hbm, None, *rest, local_idxs_hbm=idx_hbm
        )

    out = pl.kernel(
        body_fn,
        out_type=jax.ShapeDtypeStruct((b * k,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}_coop",
        # pyrefly: ignore[bad-argument-count]
    )(words.reshape(-1), lengths_in, local_idxs.astype(jnp.int32).reshape(-1))
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    return cast(jax.Array, out).reshape(b, k)


def bitmask_a2a_fits(b: int, dcp_size: int, k: int) -> bool:
    """Whether `sparsecore_topk_dcp_bitmask` supports `(b, dcp_size, k)`."""
    return (
        b >= 1
        and dcp_size >= 2
        and (dcp_size & (dcp_size - 1)) == 0
        and k > 0
        and k % (32 * LANES) == 0
        and dcp_size * k <= 2 * MAX_SLICE_WORDS
    )


def _bitmask_body(
    scores_hbm,  # i32[dcp_size * b * k], rank-major flat
    out_hbm,  # i32[dcp_size * slot_words]
    glob_vmem,
    slices_vmem,
    maskbuf_vmem,
    peer_hist_vmem,
    shared_hist_vmem,
    slice_sems,
    out_sems,
    *,
    b: int,
    k: int,
    dcp_size: int,
    p: int,
    segs: int,
    slot_words: int,
    num_waves: int,
    buf_count: int,
):
    num_subcores = 16
    num_sc_cores = 2
    cores_per_chip = num_sc_cores * num_subcores
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * num_subcores + sub

    groups_per_core = num_subcores // p
    if p == num_subcores:
        group_id = jnp.int32(0)
        s = sub
        group_base = jnp.int32(0)
    else:
        group_id = jnp.right_shift(sub, int(np.log2(p)))
        s = jnp.bitwise_and(sub, jnp.int32(p - 1))
        group_base = group_id * p

    slice_len = segs * k
    walk_chunks = slice_len // LANES
    chunks_per_seg = k // LANES
    mask_words = k // 32
    word_vecs = mask_words // LANES
    neg_inf_key = jnp.int32(KEY_NEG_INF)

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def monotone_key(bits):
        m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
        return jnp.bitwise_xor(bits, m)

    def key_window(prefix, shift):
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

    def zero_hist(bound):
        def body(i):
            glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, bound, unroll=8)(body)

    def hist_add(bucket, mask):
        dup, last = plsc.scan_count(bucket, mask=mask)
        plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)

    def exchange_hist(slot, active_hist):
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

    def reduce_scan(bound, thresh=None):
        def body(i, carry):
            run, below = carry
            v = peer_hist_vmem[pl.ds(i * LANES, LANES)]
            for t in range(1, p):
                v = v + peer_hist_vmem[pl.ds(t * NUM_BUCKETS + i * LANES, LANES)]
            c = plsc.cumsum(v) + run
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            if thresh is not None:
                below = below + plsc.all_reduce_population_count(c <= thresh)[0]
            return c[LANES - 1], below

        return plsc.parallel_loop(
            0, bound, unroll=2, carry=(jnp.int32(0), jnp.int32(0))
        )(body)  # pytype: disable=bad-argument-type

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

    def scan_and_find(bound, thresh):
        def body(i, carry):
            run, below = carry
            c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + run
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            below = below + plsc.all_reduce_population_count(c <= thresh)[0]
            return c[LANES - 1], below

        return plsc.parallel_loop(
            0, bound, unroll=2, carry=(jnp.int32(0), jnp.int32(0))
        )(body)  # pytype: disable=bad-argument-type

    def pack_and_write(buf_ref, row, whole_bucket, gate, lo_excl, hi_incl, my_take):
        @pl.when(whole_bucket)
        def _():
            for seg_idx in range(segs):
                base_chunk = seg_idx * chunks_per_seg
                for v in range(word_vecs):
                    cb = base_chunk + v * 32

                    def pack_w(bit, word_vec, cb=cb):
                        key = buf_ref[pl.ds((cb + bit) * LANES, LANES)]
                        sel = key > gate
                        return jnp.bitwise_or(
                            word_vec,
                            jnp.left_shift(sel.astype(jnp.int32), bit),
                        )

                    wvec = plsc.parallel_loop(
                        0, 32, unroll=8, carry=jnp.zeros((LANES,), jnp.int32)
                    )(pack_w)
                    maskbuf_vmem[pl.ds(seg_idx * mask_words + v * LANES, LANES)] = wvec

        @pl.when(~whole_bucket)
        def _():
            tie_rank = jnp.int32(0)
            for seg_idx in range(segs):
                base_chunk = seg_idx * chunks_per_seg
                for v in range(word_vecs):
                    cb = base_chunk + v * 32

                    def pack_r(bit, carry, cb=cb):
                        word_vec, tr = carry
                        key = buf_ref[pl.ds((cb + bit) * LANES, LANES)]
                        in_set = key > lo_excl
                        strict = key > hi_incl
                        tr_vec = (
                            plsc.cumsum(
                                in_set.astype(jnp.int32) - strict.astype(jnp.int32)
                            )
                            + tr
                        )
                        sel = strict | (in_set & (tr_vec <= my_take))
                        word_vec = jnp.bitwise_or(
                            word_vec,
                            jnp.left_shift(sel.astype(jnp.int32), bit),
                        )
                        return word_vec, tr_vec[LANES - 1]

                    wvec, tie_rank = plsc.parallel_loop(
                        0,
                        32,
                        unroll=4,
                        carry=(jnp.zeros((LANES,), jnp.int32), tie_rank),
                    )(pack_r)
                    maskbuf_vmem[pl.ds(seg_idx * mask_words + v * LANES, LANES)] = wvec

        cps = []
        for seg_idx in range(segs):
            r = s * segs + seg_idx if p > 1 else jnp.int32(seg_idx)
            dst_off = pl.multiple_of(r * slot_words + row * mask_words, LANES)
            cps.append(
                pltpu.make_async_copy(
                    maskbuf_vmem.at[pl.ds(seg_idx * mask_words, mask_words)],
                    out_hbm.at[pl.ds(dst_off, mask_words)],
                    out_sems.at[0],
                )
            )
        for cp in cps:
            cp.start()
        for cp in cps:
            cp.wait()

    if p > 1:
        assert num_waves == 1
        row = core * groups_per_core + group_id
        active = row < b

        def seg_copy(j):
            r = s * segs + j
            return pltpu.make_async_copy(
                scores_hbm.at[pl.ds(pl.multiple_of((r * b + row) * k, LANES), k)],
                slices_vmem.at[pl.ds(j * k, k)],
                slice_sems.at[0],
            )

        zero_hist(jnp.where(active, NUM_BUCKETS // LANES, 0))

        @pl.when(active)
        def _():
            for j in range(segs):
                seg_copy(j).start()
            for j in range(segs):
                seg_copy(j).wait()

            def hist0_body(i):
                key = monotone_key(slices_vmem[pl.ds(i * LANES, LANES)])
                slices_vmem[pl.ds(i * LANES, LANES)] = key
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

        exchange_hist(0, active)
        l0_bound = jnp.where(active, NUM_BUCKETS // LANES, 0)
        total, _ = reduce_scan(l0_bound)
        keep_all = total <= k
        b_star = find_bucket(l0_bound, total - k)
        cum_at = vec_at(glob_vmem, b_star)
        cum_lo = jnp.where(b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0)
        c_hi = total - cum_at
        cnt = cum_at - cum_lo
        quota = k - c_hi
        prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
        shift = jnp.int32(L0_SHIFT)
        done = (~active) | keep_all | (quota == cnt)

        def lvl_iter(i, carry):
            prefix, shift, c_hi, quota, cnt, done = carry
            lvl_shift = jnp.int32(16) - jnp.int32(8) * i
            slot = jnp.bitwise_and(i + 1, 1)
            run_lvl = active & (~done)
            hist_bound = jnp.where(run_lvl, NUM_BUCKETS // LANES, 0)
            zero_hist(hist_bound)
            active_walk = jnp.where(run_lvl, walk_chunks, 0)
            lo_excl, hi_incl = key_window(prefix, shift)

            def ref_body(ci):
                key = slices_vmem[pl.ds(ci * LANES, LANES)]
                match = (key > lo_excl) & (key <= hi_incl)
                bucket = jnp.bitwise_and(
                    jnp.right_shift(key, lvl_shift), jnp.int32(0xFF)
                )
                hist_add(bucket, match)

            plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)
            exchange_hist(slot, run_lvl)
            _, b2 = reduce_scan(hist_bound, cnt - quota)
            cum_at2 = vec_at(glob_vmem, b2)
            cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
            c_above2 = cnt - cum_at2
            cnt2 = cum_at2 - cum_lo2
            quota2 = quota - c_above2
            new_prefix = jnp.left_shift(prefix, shift - lvl_shift) | b2
            new_done = done | (quota2 == cnt2) | (quota2 == 0)
            return (
                jnp.where(done, prefix, new_prefix),
                jnp.where(done, shift, lvl_shift),
                jnp.where(done, c_hi, c_hi + c_above2),
                jnp.where(done, quota, quota2),
                jnp.where(done, cnt, cnt2),
                new_done,
            )

        prefix, shift, c_hi, quota, cnt, done = lax.fori_loop(
            0, 3, lvl_iter, (prefix, shift, c_hi, quota, cnt, done)
        )

        @pl.when(active)
        def _():
            lo_excl, hi_incl = key_window(prefix, shift)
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
                jnp.where(global_drop_all, 0, jnp.clip(quota - ties_before, 0, cnt_s)),
            )
            take_all_ties = global_take_all | ((my_take >= cnt_s) & (cnt_s > 0))
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)
            pack_and_write(
                slices_vmem, row, whole_bucket, gate, lo_excl, hi_incl, my_take
            )

        return

    # Single-subcore wave loop (p == 1, b > 16; e.g. prefill b == 512).
    l0_buckets = NUM_BUCKETS
    l0_shift = L0_SHIFT

    def piece_copy(row, slot, r):
        buf_off = pl.multiple_of(slot * slice_len, LANES)
        return pltpu.make_async_copy(
            scores_hbm.at[pl.ds(pl.multiple_of((r * b + row) * k, LANES), k)],
            slices_vmem.at[pl.ds(buf_off + r * k, k)],
            slice_sems.at[slot],
        )

    def start_fetch(wave, slot):
        row = wave * cores_per_chip + flat

        @pl.when(row < b)
        def _():
            for r in range(dcp_size):
                piece_copy(row, slot, r).start()

    def wave_body(wave, _):
        slot = jnp.bitwise_and(wave, jnp.int32(1)) if buf_count == 2 else jnp.int32(0)
        if buf_count == 2:
            next_slot = jnp.int32(1) - slot

            @pl.when(wave + 1 < num_waves)
            def _():
                start_fetch(wave + 1, next_slot)

        row = wave * cores_per_chip + flat

        @pl.when(row < b)
        def _():
            for r in range(dcp_size):
                piece_copy(row, slot, r).wait()

            buf_off = pl.multiple_of(slot * slice_len, LANES)
            buf_ref = slices_vmem.at[pl.ds(buf_off, slice_len)]

            zero_hist(l0_buckets // LANES)

            def hist0_body(i):
                key = monotone_key(buf_ref[pl.ds(i * LANES, LANES)])
                buf_ref[pl.ds(i * LANES, LANES)] = key
                bucket = jnp.right_shift(key, l0_shift) + jnp.int32(l0_buckets // 2)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)
            total = scan_glob(l0_buckets // LANES)
            keep_all = total <= k
            b_star = find_bucket(l0_buckets // LANES, total - k)
            cum_at = vec_at(glob_vmem, b_star)
            cum_lo = jnp.where(
                b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0
            )
            c_hi = total - cum_at
            cnt = cum_at - cum_lo
            quota = k - c_hi
            prefix = b_star - jnp.int32(l0_buckets // 2)
            shift = jnp.int32(l0_shift)
            done = keep_all | (quota == cnt)

            def run_lvl(lvl_shift, lvl_mask, lvl_buckets, carry):
                prefix, shift, c_hi, quota, cnt, done = carry
                hist_bound = jnp.where(done, 0, lvl_buckets // LANES)
                zero_hist(hist_bound)
                active_walk = jnp.where(done, 0, walk_chunks)
                lo_excl, hi_incl = key_window(prefix, shift)

                def ref_body(ci):
                    key = buf_ref[pl.ds(ci * LANES, LANES)]
                    match = (key > lo_excl) & (key <= hi_incl)
                    bucket = jnp.bitwise_and(
                        jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                    )
                    hist_add(bucket, match)

                plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)
                _, b2 = scan_and_find(hist_bound, cnt - quota)
                cum_at2 = vec_at(glob_vmem, b2)
                cum_lo2 = jnp.where(
                    b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0
                )
                c_above2 = cnt - cum_at2
                cnt2 = cum_at2 - cum_lo2
                quota2 = quota - c_above2
                new_prefix = jnp.left_shift(prefix, shift - lvl_shift) | b2
                new_done = done | (quota2 == cnt2) | (quota2 == 0)
                return (
                    jnp.where(done, prefix, new_prefix),
                    jnp.where(done, shift, jnp.int32(lvl_shift)),
                    jnp.where(done, c_hi, c_hi + c_above2),
                    jnp.where(done, quota, quota2),
                    jnp.where(done, cnt, cnt2),
                    new_done,
                )

            carry = (prefix, shift, c_hi, quota, cnt, done)
            levels = tuple((s_, m_, NUM_BUCKETS) for s_, m_ in REFINEMENT_LEVELS)
            for lvl_shift, lvl_mask, lvl_buckets in levels:
                carry = run_lvl(lvl_shift, lvl_mask, lvl_buckets, carry)
            prefix, shift, c_hi, quota, cnt, done = carry

            lo_excl, hi_incl = key_window(prefix, shift)
            my_take = jnp.where(keep_all, 0, quota)
            take_all_ties = keep_all | (my_take >= cnt)
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)
            pack_and_write(buf_ref, row, whole_bucket, gate, lo_excl, hi_incl, my_take)

        return None

    start_fetch(jnp.int32(0), jnp.int32(0))
    lax.fori_loop(0, num_waves, wave_body, None)


@functools.partial(
    jax.jit,
    static_argnames=("k", "num_rows", "dcp_size", "slot_words", "scheduling_group_id"),
)
def sparsecore_topk_dcp_bitmask(
    scores: jax.Array,  # i32[dcp_size * num_rows * k] (or f32 bits), rank-major
    k: int,
    *,
    num_rows: int,
    dcp_size: int,
    slot_words: int,
    scheduling_group_id: int | None = None,
) -> jax.Array:  # i32[dcp_size * slot_words]
    """Exact global top-k emitting lane-packed 2048-bit winner bitmasks per rank.

    Reads rank-major flat `scores` (`scores[r * num_rows * k + row * k + j]`)
    without transpose or 2-D relayout. For `num_rows <= 16`, splits each row
    cooperatively across `p` subcores (largest power of two `<= min(16, dcp_size,
    32 // num_rows)`) and writes each subcore's owned ranks' bitmasks directly
    to `out_hbm` with zero cross-subcore winner gather. For `num_rows > 16`,
    runs a double-buffered single-subcore wave loop with 8-bit radix.
    """
    b = num_rows
    if not bitmask_a2a_fits(b, dcp_size, k):
        raise ValueError(
            f"bitmask_a2a unsupported for b={b}, dcp_size={dcp_size}, k={k}"
        )
    if scores.shape != (dcp_size * b * k,):
        raise ValueError(
            f"Expected scores shape {(dcp_size * b * k,)}, got {scores.shape}"
        )
    mask_words = k // 32
    if slot_words < b * mask_words or slot_words % LANES != 0:
        raise ValueError(
            f"Invalid slot_words={slot_words} for b={b}, mask_words={mask_words}"
        )
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    if b <= 16:
        p = 1
        max_p = min(sc.num_subcores, dcp_size, 32 // b)
        while p * 2 <= max_p:
            p *= 2
    else:
        p = 1
    segs = dcp_size // p
    slice_len = segs * k
    num_waves = 1 if p > 1 else _cdiv(b, sc.num_cores * sc.num_subcores)
    buf_count = 1 if (p > 1 or num_waves == 1 or slice_len > MAX_SLICE_WORDS) else 2
    glob_buckets = NUM_BUCKETS

    words = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    )
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    scratch_types = (
        pltpu.VMEM((glob_buckets + LANES,), jnp.int32),  # glob_vmem
        pltpu.VMEM((buf_count * slice_len + LANES,), jnp.int32),  # slices_vmem
        pltpu.VMEM((segs * mask_words + LANES,), jnp.int32),  # maskbuf_vmem
        pltpu.VMEM((p * NUM_BUCKETS + LANES,), jnp.int32)
        if p > 1
        else None,  # peer_hist_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * NUM_BUCKETS,), jnp.int32)
        if p > 1
        else None,  # shared_hist_vmem
        pltpu.SemaphoreType.DMA((buf_count,)),  # slice_sems
        pltpu.SemaphoreType.DMA((1,)),  # out_sems
    )
    body = functools.partial(
        _bitmask_body,
        b=b,
        k=k,
        dcp_size=dcp_size,
        p=p,
        segs=segs,
        slot_words=slot_words,
        num_waves=num_waves,
        buf_count=buf_count,
    )
    out = pl.kernel(
        body,
        out_type=jax.ShapeDtypeStruct((dcp_size * slot_words,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_bitmask_b{b}_d{dcp_size}_k{k}_p{p}",
    )(words)
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    return cast(jax.Array, out)

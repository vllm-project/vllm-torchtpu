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

Hierarchical 2-stage multi-subcore selection:
1. For any batch size B (including B = 1, 2, 4, 8, 16, 32) and N in 2048..256K,
   rows are partitioned into P slices (where B * P <= 32) so that all 32
   subcores
   on the chip are utilized in parallel with zero inter-subcore synchronization.
2. In Stage 1, all 32 subcores independently find local top-k candidates on
their
   slice in lock-free, single-subcore mode.
3. In Stage 2, candidate scores are merged on SparseCore to produce the exact
   global top-k column indices.

Output rows are the top-k column indices in unspecified order, ``-1``
suffix-padded, matching an exact top-k over the given scores as a set (equal
boundary scores may be broken differently). ``-inf`` scores and positions at
or beyond ``row_lengths`` are never selected. NaNs are unsupported.
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

LANES = 16
NUM_BUCKETS = 256
# Largest per-subcore resident slice, in 32-bit words (128KB; double-buffered by
# emit_pipeline to 256KB out of the 512KB tile memory).
MAX_SLICE_WORDS = 32 * 1024
# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8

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


class _Bits:
    """A score buffer read and written as int32 bits, whatever its dtype."""

    def __init__(self, ref):
        self.ref = ref

    def __getitem__(self, index):
        values = self.ref[index]
        return values if values.dtype == jnp.int32 else values.view(jnp.int32)

    def __setitem__(self, index, bits):
        self.ref[index] = (
            bits if self.ref.dtype == jnp.int32 else bits.view(self.ref.dtype)
        )


def _topk_body(
    scores_hbm,  # i32[padded_b * slice_len], or [b // slices, slices * slice_len]
    #              fp32 scores or their bits in the TensorCore tiling
    lengths_hbm,  # i32[padded_b, LANES]
    out_hbm,  # i32[padded_b, k]
    keys_hbm,  # i32[padded_b, k]          (fp32 winner score bits)
    glob_vmem,  # i32[NUM_BUCKETS + LANES] (histogram, then its prefix sum)
    rowbuf_vmem,  # i32[k + LANES]          (winner indices for one row)
    keybuf_vmem,  # i32[k + LANES]          (winner score bits for one row)
    slice_vmem,  # [buffers * slice_len]    (the scores' dtype; live prefixes)
    limits_vmem,  # i32[num_waves * LANES] (this subcore's row lengths)
    slice_sems,  # DMA[buffers]
    *,
    b: int,
    n: int,
    k: int,
    slice_len: int,
    copy_chunk: int,
    num_waves: int,
    write_empty: bool,
    slices: int = 1,
):
    """Indices plus each winner's score."""
    # `keys_hbm` is i32[padded_b, k]: the fp32 score bits of each winner, paired
    # slot for slot with out_hbm, so the caller need not gather the scores back.
    del write_empty

    num_subcores = 16
    num_sc_cores = 2
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * num_subcores + sub

    lane_iota = jnp.arange(LANES, dtype=jnp.int32)
    neg_inf_key = jnp.int32(KEY_NEG_INF)
    cores_per_chip = num_sc_cores * num_subcores

    def physical_row(w):
        """The input/output row wave `w` hands this subcore. Rows are `slices`
        consecutive slices of each logical row; wave slots take them slice-major,
        so every subcore gets each slice position in turn rather than always the
        same one (a short row leaves its later slices empty)."""
        slot = w * cores_per_chip + flat
        if slices == 1:
            return slot
        rows = b // slices
        return jnp.where(slot < b, slot % rows * slices + slot // rows, slot)

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def monotone_key(bits):
        m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
        return jnp.bitwise_xor(bits, m)

    def key_window(prefix, shift):
        """Scalar bounds of the key range ``key >> shift == prefix``.

        Returns ``(lo_excl, hi_incl)`` so that a bucket test is two plain compares
        against loop-invariant scalars, with no per-element shift:

          ``key >> shift >= prefix``  <=>  ``key > lo_excl``
          ``key >> shift >  prefix``  <=>  ``key > hi_incl``

        Both bounds are floored at the ``-inf`` sentinel key, so ``key > lo_excl``
        also rejects ``-inf`` and the poisoned tail lanes. That lets every scan
        below drop its separate validity test.
        """
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

    def zero_hist(bound):
        def body(i):
            glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, bound, unroll=8)(body)

    def hist_add(bucket, mask):
        """Accumulates one chunk's bucket counts into the histogram."""
        # ``dup`` counts occurrences inclusive of the element itself, so at a
        # ``last`` position it already holds the chunk's total for that bucket.
        dup, last = plsc.scan_count(bucket, mask=mask)
        plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)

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

    def score_block(w):
        # Row r's slice s of the [b // slices, slices * slice_len] scores is
        # block (r, s).
        slot = w * cores_per_chip + flat
        rows = b // slices
        return slot % rows, slot // rows

    def live_words(w):
        """The scored prefix of wave `w`'s row: `i_hi` of `pipeline_step`."""
        eff_len = jnp.minimum(vec_at(limits_vmem, w * LANES), n)
        eff_len = jnp.where(physical_row(w) < b, eff_len, 0)
        return jnp.where(eff_len > 0, jnp.minimum(slice_len, eff_len), 0)

    def copy_live_prefix(w, start):
        """Start (or wait for) the copy of wave `w`'s live prefix into its
        buffer, in whole chunks. Words past the prefix are never read, so a
        short row, a padding row or a slice past its row's length moves no
        dead scores."""
        buffer = w % 2 if num_waves > 1 else 0
        if scores_hbm.ndim == 2:
            r, s = score_block(w)
            source = scores_hbm.at[r]
        else:
            source, s = scores_hbm, physical_row(w)

        @pl.loop(0, pl.cdiv(live_words(w), copy_chunk))
        def _(c):
            copy = pltpu.make_async_copy(
                source.at[pl.ds(s * slice_len + c * copy_chunk, copy_chunk)],
                slice_vmem.at[pl.ds(buffer * slice_len + c * copy_chunk, copy_chunk)],
                slice_sems.at[buffer],
            )
            if start:
                copy.start()
            else:
                copy.wait()

        return _Bits(slice_vmem.at[pl.ds(buffer * slice_len, slice_len)])

    def pipeline_step(out_vmem, keys_vmem):
        w = pl.program_id(0)

        @pl.when(w == 0)
        def _():
            copy_live_prefix(w, start=True)

        scores_vmem = copy_live_prefix(w, start=False)

        @pl.when(w + 1 < num_waves)
        def _():
            copy_live_prefix(w + 1, start=True)

        active = physical_row(w) < b
        i_hi = live_words(w)
        walk_chunks = _cdiv_dyn(i_hi)

        zero_hist(NUM_BUCKETS // LANES)

        @pl.when(i_hi > 0)
        def _():
            # Poison the ragged lanes of the final chunk with -inf once, so that no
            # later scan has to re-test ``j < i_hi``.
            tail = (walk_chunks - 1) * LANES
            scores_vmem[pl.ds(tail, LANES)] = jnp.where(
                tail + lane_iota < i_hi,
                scores_vmem[pl.ds(tail, LANES)],
                jnp.int32(BITS_NEG_INF),
            )

            # Convert to monotone keys in place and histogram the top byte in the
            # same pass, so the slice is read once instead of twice.
            def hist0_body(i):
                key = monotone_key(scores_vmem[pl.ds(i * LANES, LANES)])
                scores_vmem[pl.ds(i * LANES, LANES)] = key
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

        total = scan_glob(NUM_BUCKETS // LANES)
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

        for lvl_shift, lvl_mask in REFINEMENT_LEVELS:
            hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
            zero_hist(hist_bound)
            active_walk = jnp.where(done, 0, walk_chunks)
            lo_excl, hi_incl = key_window(prefix, shift)

            def ref_body(
                i,
                lvl_shift=lvl_shift,
                lvl_mask=lvl_mask,
                lo_excl=lo_excl,
                hi_incl=hi_incl,
            ):
                key = scores_vmem[pl.ds(i * LANES, LANES)]
                match = (key > lo_excl) & (key <= hi_incl)
                bucket = jnp.bitwise_and(
                    jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                )
                hist_add(bucket, match)

            plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)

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
            done = new_done

        my_take = jnp.where(keep_all, 0, quota)

        def fill_body(i):
            rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
            # Padding slots must read back as -inf, the same value the
            # caller used to substitute for a -1 index.
            keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
                (LANES,), BITS_NEG_INF, jnp.int32
            )

        fill_bound = jnp.where(total < k, k // LANES, 0)
        plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

        # The winning set is ``key >> shift >= prefix`` minus however many of the
        # boundary-bucket ties do not fit in the quota. Ranking those ties costs a
        # per-chunk cumsum plus a second serial carry, but it is only needed when
        # the quota splits the bucket -- i.e. when the boundary score is an exact
        # fp32 duplicate. Whenever the bucket is taken whole (which includes
        # ``keep_all``) or dropped whole, selection collapses to one compare
        # against a loop-invariant scalar.
        lo_excl, hi_incl = key_window(prefix, shift)
        take_all_ties = keep_all | (my_take >= cnt)
        gate = jnp.where(take_all_ties, lo_excl, hi_incl)
        whole_bucket = take_all_ties | (my_take <= 0)
        emit_chunks = jnp.where(active, walk_chunks, 0)

        def emit(i, woff, key, sel):
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(woff, LANES)],
                i * LANES + lane_iota,
                mask=sel,
            )
            # monotone_key is an involution, so this recovers the original
            # fp32 bits. Same woff and same mask, so the two compactions
            # stay aligned slot for slot.
            plsc.store_compressed(
                keybuf_vmem.at[pl.ds(woff, LANES)],
                monotone_key(key),
                mask=sel,
            )
            return woff + plsc.all_reduce_population_count(sel)[0]

        def emit_whole(i, woff):
            key = scores_vmem[pl.ds(i * LANES, LANES)]
            return emit(i, woff, key, key > gate)

        plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, emit_chunks, 0),
            unroll=SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit_whole)  # pytype: disable=bad-argument-type

        def emit_ranked(i, carry):
            woff, rank = carry
            key = scores_vmem[pl.ds(i * LANES, LANES)]
            in_set = key > lo_excl
            strict = key > hi_incl
            # ``strict`` implies ``in_set``, so the difference is the tie mask.
            tie_rank = (
                plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32)) + rank
            )
            sel = strict | (in_set & (tie_rank <= my_take))
            return emit(i, woff, key, sel), tie_rank[LANES - 1]

        plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, 0, emit_chunks),
            unroll=4,
            carry=(jnp.int32(0), jnp.int32(0)),
        )(emit_ranked)

        def copy_out(i):
            out_vmem[pl.ds(i * LANES, LANES)] = rowbuf_vmem[pl.ds(i * LANES, LANES)]
            keys_vmem[pl.ds(i * LANES, LANES)] = keybuf_vmem[pl.ds(i * LANES, LANES)]

        plsc.parallel_loop(0, k // LANES, unroll=4)(copy_out)

    # Every wave's row length first: a wave's scores are fetched one wave
    # ahead, sized by its length.
    @pl.loop(0, num_waves)
    def _(w):
        pltpu.make_async_copy(
            lengths_hbm.at[pl.ds(physical_row(w) * LANES, LANES)],
            limits_vmem.at[pl.ds(w * LANES, LANES)],
            slice_sems.at[0],
        ).start()

    @pl.loop(0, num_waves)
    def _(w):
        pltpu.make_async_copy(
            lengths_hbm.at[pl.ds(0, LANES)],
            limits_vmem.at[pl.ds(w * LANES, LANES)],
            slice_sems.at[0],
        ).wait()

    buf_count = 1 if num_waves == 1 else 2
    out_specs = (
        pl.BlockSpec(
            (k,),
            lambda w: (physical_row(w),),
            pipeline_mode=pl.Buffered(buf_count),
        ),
        pl.BlockSpec(
            (k,),
            lambda w: (physical_row(w),),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    pltpu.emit_pipeline(
        pipeline_step,
        grid=(num_waves,),
        in_specs=(),
        out_specs=out_specs,
    )(out_hbm, keys_hbm)


def supports_topk_width(k: int) -> bool:
    """Whether the direct selector supports this output width."""
    return 0 < k <= 4096 and k % LANES == 0


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n]
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    write_empty: bool = True,
    scheduling_group_id: int | None = None,
    slices: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Single-stage lock-free SparseCore top-k on 32 subcores.

    ``scores`` may be f32 or the same values already bitcast to i32; the kernel
    compares raw bits either way. ``slices``: each run of that many consecutive
    rows is one row cut into slices (stage 1 of `sparsecore_topk`); subcores
    then take the rows slice-major (`_topk_body`), which changes no result.

    Returns each winner's score as i32 bits, paired slot-for-slot with the
    returned indices, and the bits of ``-inf`` in the pad slots.
    """
    b, n = scores.shape
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    slice_len = _align_to(n, LANES)
    num_waves = _cdiv(b, 32)
    padded_b = num_waves * 32
    pad_n = slice_len - n
    # Slices that start on whole (8, 128) tiles are read in place from the
    # scores' TensorCore layout; a flat view would relayout the whole array.
    tiled = pad_n == 0 and slice_len % 128 == 0
    if tiled:
        words = scores.reshape(b // slices, slices * slice_len)
    else:
        words = (
            scores
            if scores.dtype == jnp.int32
            else jax.lax.bitcast_convert_type(scores, jnp.int32)
        )
        if padded_b > b or pad_n > 0:
            words = jnp.pad(words, ((0, padded_b - b), (0, pad_n)))
        words = words.reshape(-1)

    lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
    lengths_2d = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1)))

    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    slot_type = jax.ShapeDtypeStruct((padded_b * k,), jnp.int32)
    out_type = (slot_type, slot_type)

    buffers = 1 if num_waves == 1 else 2
    scratch_types = (
        pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),
        pltpu.VMEM((k + LANES,), jnp.int32),
        pltpu.VMEM((k + LANES,), jnp.int32),
        pltpu.VMEM((buffers * slice_len,), words.dtype),
        pltpu.VMEM((num_waves * LANES,), jnp.int32),
        pltpu.SemaphoreType.DMA((buffers,)),
    )
    # Live prefixes move in whole chunks of this many words.
    copy_chunk = next(
        c for c in (2048, 1024, 512, 256, 128, 64, 32, LANES) if slice_len % c == 0
    )

    out = pl.kernel(
        functools.partial(
            _topk_body,
            b=b,
            n=n,
            k=k,
            slice_len=slice_len,
            copy_chunk=copy_chunk,
            num_waves=num_waves,
            write_empty=write_empty,
            slices=slices,
        ),
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            needs_layout_passes=False,
            use_tc_tiling_on_sc=tiled,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_direct_b{b}_n{n}_k{k}",
    )(words, lengths_2d.reshape(-1))
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    slots, keys = cast(tuple[jax.Array, jax.Array], out)
    slots_2d = slots.reshape(padded_b, k)[:b]
    keys_2d = keys.reshape(padded_b, k)[:b]
    return slots_2d, keys_2d


def _pick_partition(b: int, n: int, k: int) -> int:
    """Picks the power-of-two partition factor P (1..32) per row to maximize

    subcore utilization across all 32 subcores while fitting in VMEM.
    """
    p_min = _cdiv(n, MAX_SLICE_WORDS)
    p = 1
    while p < p_min:
        p *= 2

    max_p = 32 // b if b < 32 else 1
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
        "stage2_scheduling_group_id",
        "return_scores",
    ),
)
def sparsecore_topk(
    scores: jax.Array,  # f32[b, n] or i32[b, n] of f32 bits
    k: int,
    row_lengths: jax.Array | None = None,  # i32[b], defaults to n
    *,
    write_empty_rows: bool = True,
    scheduling_group_id: int | None = None,
    stage2_scheduling_group_id: int | None = None,
    return_scores: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:  # i32[b, k] or (i32[b, k], i32[b, k])
    """Exact top-k indices per row, unsorted, -1 suffix-padded.

    Uses 2-stage hierarchical subcore selection when b < 32 or n > 64K to utilize
    all 32 subcores in parallel without inter-core barrier overhead.

    On the two-stage path, stage 1 emits each winner's score alongside its index,
    feeding directly into stage 2 without an intermediate HBM score gather.

    ``scores`` may be f32 or i32 holding those f32 bits; the comparison is on
    raw bits either way.

    ``scheduling_group_id`` and ``stage2_scheduling_group_id`` place each stage
    in an XLA scheduling group, so each can overlap a different caller's
    TensorCore work. Stage 2 only exists on the two-stage path.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D, got {scores.shape}")
    if scores.dtype not in (jnp.float32, jnp.int32):
        raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
    b, n = scores.shape
    if n % LANES != 0:
        raise ValueError(f"{n=} must be a multiple of {LANES}")
    if not supports_topk_width(k):
        raise ValueError(f"{k=} must be a positive multiple of {LANES}, at most 4096")

    if row_lengths is None:
        row_lengths = jnp.full((b,), n, jnp.int32)
    else:
        row_lengths = row_lengths.astype(jnp.int32)

    p = _pick_partition(b, n, k)

    # Fast-path: single-stage execution when p == 1
    if p == 1:
        slots, keys = _sc_topk_direct(
            scores,
            k,
            row_lengths,
            write_empty=write_empty_rows,
            scheduling_group_id=scheduling_group_id,
        )
        if return_scores:
            return slots, keys
        return slots

    # Stage 1: Partition each row into P slices and find local top-k candidates
    n_p = n // p
    k_p = min(k, n_p)
    scores_p = scores.reshape(b * p, n_p)

    offsets = jnp.arange(p, dtype=jnp.int32) * n_p
    lengths_p = jnp.clip(row_lengths[:, None] - offsets[None, :], 0, n_p).reshape(b * p)

    local_slots, cand_scores = _sc_topk_direct(
        scores_p,
        k_p,
        lengths_p,
        write_empty=True,
        scheduling_group_id=scheduling_group_id,
        slices=p,
    )
    local_indices = local_slots.reshape(b, p, k_p)
    cand_scores = cand_scores.reshape(b, p * k_p)

    # Map local indices to global column indices
    global_cand_indices = jnp.where(
        local_indices < 0,
        -1,
        offsets[None, :, None] + local_indices,
    ).reshape(b, p * k_p)

    # Stage 2: Merge the P * k_p candidates to select the final top-k. Slices at
    # or past the row's length hold only -inf pads, which are never selected:
    # the merge stops before them.
    cand_lengths = jnp.clip(row_lengths + (n_p - 1), 0, p * n_p) // n_p * k_p

    if p * k_p > MAX_SLICE_WORDS:
        # Too wide for one slice; recurse so stage 2 partitions in turn. `k_p`
        # is `k` whenever `p > 1`, so `p * k_p < n` and this terminates.
        final_cand_slots, final_cand_scores = sparsecore_topk(
            cand_scores,
            k,
            row_lengths=cand_lengths,
            write_empty_rows=write_empty_rows,
            scheduling_group_id=stage2_scheduling_group_id,
            return_scores=True,
        )
    else:
        final_cand_slots, final_cand_scores = _sc_topk_direct(
            cand_scores,
            k,
            cand_lengths,
            write_empty=write_empty_rows,
            scheduling_group_id=stage2_scheduling_group_id,
        )

    # Map candidate slots back to original column indices. XLA offloads this
    # take to a SparseCore gather, which serializes on repeated indices, so
    # pad slots (all of an empty row's) read distinct columns, then drop out.
    spread = jnp.arange(k, dtype=jnp.int32) % (p * k_p)
    safe_slots = jnp.where(final_cand_slots >= 0, final_cand_slots, spread[None, :])
    final_indices = jnp.take_along_axis(global_cand_indices, safe_slots, axis=1)
    final_indices = jnp.where(final_cand_slots >= 0, final_indices, -1)

    if return_scores:
        return final_indices, final_cand_scores
    return final_indices

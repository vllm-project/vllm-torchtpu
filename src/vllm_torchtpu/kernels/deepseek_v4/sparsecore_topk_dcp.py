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
"""Exact top-k over a row split across DCP ranks, in one SparseCore pass.

Each DCP rank holds its own part of every row (its shard of the KV cache's
scores). The exact top-k of the whole row is found with the same radix select
as `sparsecore_topk`, except that every level's histogram is summed over the
ranks before the bucket is picked:

1. Each subcore takes up to `MAX_ROWS` of its rank's row parts per pass and
   builds one 256-bucket histogram per row and level. Parts that fit tile
   memory (`ROW_WORDS`) are fetched once; longer ones are streamed from HBM
   again at every level, so the pass still exchanges all its rows at once.
2. The scalar subcore of each SparseCore exchanges its core's histograms with
   the same core on the other ranks (remote DMA into `VMEM_SHARED`), the
   ranks' histograms of a row are summed, and the bucket is picked. Four
   levels of 8 bits resolve the k-th score exactly.
3. Each rank then emits only its own winners. Ties at the k-th score go to the
   lower ranks first, from the ranks' own counts in the final bucket.
4. With `compact`, a streamed part is read whole only until its survivors
   (its keys in the current window or above it: this rank's counts say how
   many before the pass) fit a cap (`_compact_cap`). That level's pass copies them,
   with their columns and in column order, to a survivor buffer in HBM and
   takes the level's histogram from them; the later levels and the emit read
   only them. The same histograms and the same output.

Each row has an owner rank, which alone receives the row's histograms, sums
and picks, and sends each rank back the row's state: two short rounds per
level, and a rank sends each histogram once rather than to every peer. Every
level of a pass costs those rounds' latency whatever the rows' length, so the
kernel is for prefill-sized calls; decode keeps the candidate merge.

The output is this rank's share of every row's top-k, as positions in its own
part of the row, packed into a prefix and `-1` padded. Across the ranks the
rows hold exactly the global top-k, so there is no candidate exchange and no
second top-k: the hierarchical local top-k, all-gather and merge collapse into
one pass.
"""

import functools
import math
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.pallas import core as pallas_core
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    BITS_NEG_INF,
    KEY_NEG_INF,
    L0_SHIFT,
    LANES,
    MONO_MASK,
    NUM_BUCKETS,
    REFINEMENT_LEVELS,
    SCAN_UNROLL,
)

# Tile memory for resident row parts per subcore (256 KB of 512 KB), and the
# most row parts a subcore holds at once. A pass over the rows exchanges
# histograms once per level, so short parts are batched up to MAX_ROWS deep.
ROW_WORDS = 64 * 1024
SEG_WORDS = ROW_WORDS // 2
MAX_ROWS = 8
NUM_CORES = 2
NUM_SUBCORES = 16
ROWS_PER_PASS = NUM_CORES * NUM_SUBCORES
NUM_LEVELS = 1 + len(REFINEMENT_LEVELS)
# Survivors a streamed part may keep under `compact` (module docstring, 4), at
# most: room for a 480K-context part's level-1 survivors (~9K of 242K keys on
# the region bench), half a SEG_WORDS segment. `_compact_cap` gives what tile
# memory leaves room for.
COMPACT_CAP = 16384
# Tile-memory words `_compact_cap` leaves unallocated as a margin (the dcp16
# build compiles at 122,864 of 131,072 words), and the fewest survivors worth
# two buffers: below that the later levels' reads of a part are short anyway.
TILE_RESERVE_WORDS = 8 * 1024
MIN_COMPACT_CAP = 2048

# Per-row selection state in SMEM, NF words per row: the row, its part's
# length on this rank (its survivors' once compacted), the selection, whether
# the part was compacted, and how many of its keys lie above the window.
(
    F_ROW,
    F_LEN,
    F_PREFIX,
    F_SHIFT,
    F_QUOTA,
    F_DONE,
    F_KEEP,
    F_MINE,
    F_BEFORE,
    F_COMP,
    F_ABOVE,
) = range(11)
NF = 11
# The state an owner sends back, one STATE_WORDS vector per row and rank.
STATE_FIELDS = (F_PREFIX, F_SHIFT, F_QUOTA, F_DONE, F_KEEP, F_MINE, F_BEFORE)
STATE_WORDS = LANES


def _align16(x):
    return jnp.bitwise_and(x + (LANES - 1), jnp.int32(-LANES))


def _scratch_words(b: int, k: int, dcp_size: int) -> int:
    """Tile-memory words of a vector subcore's scratch without `compact`, as
    `sparsecore_topk_dcp` allocates it."""
    pad = ROWS_PER_PASS * MAX_ROWS + LANES
    return (
        ROW_WORDS  # rows_vmem
        + (1 + dcp_size) * MAX_ROWS * NUM_BUCKETS  # hist_vmem, peer_vmem
        + NUM_BUCKETS
        + LANES  # glob_vmem
        + k
        + LANES  # rowbuf_vmem
        + dcp_size * MAX_ROWS * STATE_WORDS  # state_vmem
        + 2 * (b + pad)  # len_vmem, bnd_vmem
        + LANES  # ctrl_vmem
    )


def _compact_cap(b: int, n: int, k: int, dcp_size: int, tile_words: int) -> int:
    """Survivors a streamed part may keep under `compact`: COMPACT_CAP, or as
    many as the two survivor buffers leave room for in `tile_words` of tile
    memory; 0 (no compaction) when that is under MIN_COMPACT_CAP or when no
    part can be streamed (a pass's rows always fit ROW_WORDS)."""
    if MAX_ROWS * n <= ROW_WORDS:
        return 0
    room = tile_words - TILE_RESERVE_WORDS - _scratch_words(b, k, dcp_size)
    cap = min(COMPACT_CAP, (room // 2 - LANES) // LANES * LANES)
    return cap if cap >= MIN_COMPACT_CAP else 0


def score_keys(bits):
    """int32 keys of f32 score bits that order as the scores do (-inf to
    KEY_NEG_INF): what `sparsecore_topk_dcp(keys_in=True)` reads."""
    return jnp.bitwise_xor(
        bits, jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
    )


def _signal(sem, **device):
    pl.semaphore_signal(sem, 1, device_id=device, device_id_type=pl.DeviceIdType.MESH)


def _vector_body(
    scores_hbm,  # i32[b * n], this rank's parts of the rows
    lengths_hbm,  # i32[b + pad], this rank's part lengths
    bounds_hbm,  # i32[b + pad], the same on every rank, >= every rank's length
    after_hbm,  # i32[LANES], only orders this call after another
    out_hbm,  # i32[b * k]
    surv_hbm=None,  # i32[ROWS_PER_PASS * MAX_ROWS * 2 * cap], `compact`
    *,
    rows_vmem,
    hist_vmem,
    peer_vmem,
    glob_vmem,
    rowbuf_vmem,
    state_vmem,
    len_vmem,
    bnd_vmem,
    ctrl_vmem,
    state_smem,
    hist_shared,
    state_shared,
    ctrl_shared,
    v2s_sem,
    s2v_sem,
    row_sem,
    seg_sems,
    copy_sem,
    b: int,
    n: int,
    k: int,
    dcp_size: int,
    axis_name: str,
    spread_pick: bool,
    keys_in: bool,
    compact: bool,
    cap: int,
    help_smem: Any = None,
    surv_keys_vmem: Any = None,
    surv_cols_vmem: Any = None,
    **_,
):
    del after_hbm
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * NUM_SUBCORES + sub
    rank = lax.axis_index(axis_name)
    lane_iota = jnp.arange(LANES, dtype=jnp.int32)
    neg_inf_key = jnp.int32(KEY_NEG_INF)
    # What -inf reads as in `scores_hbm`.
    neg_inf_word = neg_inf_key if keys_in else jnp.int32(BITS_NEG_INF)
    # One rank's histograms of this subcore's rows in peer_vmem.
    rank_words = MAX_ROWS * NUM_BUCKETS
    # Row (sub, j) belongs to rank `sub % dcp_size`. A block of hist_shared
    # holds one rank's histograms of one owner's rows.
    per_owner = NUM_SUBCORES // dcp_size
    my_owner = jnp.bitwise_and(sub, dcp_size - 1)
    my_slot = jnp.right_shift(sub, dcp_size.bit_length() - 1)
    block = per_owner * MAX_ROWS * NUM_BUCKETS
    state_block = per_owner * MAX_ROWS * STATE_WORDS

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def get(j, f):
        return state_smem[j * NF + f]

    def put(j, f, v):
        state_smem[j * NF + f] = v

    def key_window(prefix, shift):
        """Scalar bounds of the key range ``key >> shift == prefix``."""
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

    def hist_add(hist, bucket, mask):
        dup, last = plsc.scan_count(bucket, mask=mask)
        plsc.addupdate_scatter(hist, (bucket,), dup, mask=last)

    # Loop carries start from `jnp.asarray(0, jnp.int32)`, which is what
    # `jnp.int32(0)` calls, spelled so that type checkers see an Array and
    # match `plsc.parallel_loop`'s carry overload.
    def scan_glob():
        def body(i, carry):
            c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + carry
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            return c[LANES - 1]

        return plsc.parallel_loop(
            0, NUM_BUCKETS // LANES, unroll=2, carry=jnp.asarray(0, jnp.int32)
        )(body)  # pytype: disable=bad-argument-type

    def find_bucket(thresh):
        def body(i, cnt):
            below = glob_vmem[pl.ds(i * LANES, LANES)] <= thresh
            return cnt + plsc.all_reduce_population_count(below)[0]

        return plsc.parallel_loop(
            0, NUM_BUCKETS // LANES, unroll=2, carry=jnp.asarray(0, jnp.int32)
        )(body)  # pytype: disable=bad-argument-type

    def post(ctrl):
        """Tells the scalar subcore `ctrl` (see `_scalar_body`) once all 16
        subcores are here."""

        @pl.when(sub == 0)
        def _():
            ctrl_vmem[...] = jnp.full((LANES,), ctrl, jnp.int32)
            pltpu.sync_copy(ctrl_vmem, ctrl_shared)

        _signal(v2s_sem, core=core)

    def handoff(first=False):
        """Hands the staged data to the scalar subcore and waits for its round;
        the first round of a pass also tells it the pass goes on."""
        if first:
            post(1)
        else:
            _signal(v2s_sem, core=core)
        pl.semaphore_wait(s2v_sem, 1)

    def copy_all(pairs):
        """Copies every (src, dst) ref pair, all in flight at once."""
        copies = [pltpu.make_async_copy(src, dst, copy_sem) for src, dst in pairs]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    def gather(srcs, words):
        """Copies `words` from each rank's ref in `srcs` to its peer_vmem slot."""
        copy_all(
            (src, peer_vmem.at[pl.ds(d * rank_words, words)])
            for d, src in enumerate(srcs)
        )

    pltpu.sync_copy(lengths_hbm, len_vmem)
    pltpu.sync_copy(bounds_hbm, bnd_vmem)

    # Rows past the last one any rank sees anything of are padding everywhere.
    def last_live(i, m):
        bound = bnd_vmem[pl.ds(i * LANES, LANES)]
        live = jnp.where(bound > 0, i * LANES + lane_iota + 1, 0)
        return jnp.maximum(m, plsc.cummax(live)[LANES - 1])

    num_live = plsc.parallel_loop(
        0, (b + LANES - 1) // LANES, carry=jnp.asarray(0, jnp.int32)
    )(last_live)  # pytype: disable=bad-argument-type

    def mask_tail(part, length, fill=neg_inf_word):
        """`fill` (-inf) past `length` in the last 16-word chunk of `part`."""
        tail = jnp.bitwise_and(length - 1, jnp.int32(-LANES))

        @pl.when(length > 0)
        def _():
            part[pl.ds(tail, LANES)] = jnp.where(
                tail + lane_iota < length,
                part[pl.ds(tail, LANES)],
                fill,
            )

    def compacted(j):
        return get(j, F_COMP) != 0 if compact else jnp.bool_(False)

    def surv_base(j):
        """Row slot `j`'s survivor keys in surv_hbm; its columns follow."""
        return (flat * MAX_ROWS + j) * (2 * cap)

    # The stream of a pass whose rows do not fit, after the rows' states in
    # state_smem: the rows_vmem half the next segment lands in, and the row
    # whose first segment is already on its way there (-1: none).
    S_HALF, S_NEXT = MAX_ROWS * NF, MAX_ROWS * NF + 1

    def num_segments(j):
        return jnp.right_shift(
            get(j, F_LEN) + (SEG_WORDS - 1), SEG_WORDS.bit_length() - 1
        )

    def seg_copy(j, seg, half, src_hbm=scores_hbm, src=None):
        words = _align16(jnp.minimum(get(j, F_LEN) - seg * SEG_WORDS, SEG_WORDS))
        if src is None:
            src = get(j, F_ROW) * n + seg * SEG_WORDS
        return pltpu.make_async_copy(
            src_hbm.at[pl.ds(pl.multiple_of(src, LANES), words)],
            rows_vmem.at[pl.ds(pl.multiple_of(half * SEG_WORDS, LANES), words)],
            seg_sems.at[half],
        )

    def seg_start(j, seg, half):
        """Starts row `j`'s segment `seg`: of its part, or of its survivors
        (one segment) once compacted. `seg_copy(...).wait()` waits for either."""
        if not compact:
            seg_copy(j, seg, half).start()
            return
        comp = compacted(j)
        pl.when(~comp)(lambda: seg_copy(j, seg, half).start())
        pl.when(comp)(lambda: seg_copy(j, seg, half, surv_hbm, surv_base(j)).start())

    def for_segments(
        j, carry, *, stride, streamed, nrows, keys, body, then, live, then_live=True
    ):
        """Folds `body(part, length, col0, carry)` over row `j`'s segments.

        A pass whose rows fit tile memory fetches each once into its slot, and
        the row is one segment: level 0 (`keys=False`) masks it and turns it
        into keys in its own loop, later levels and the emit reuse them. A pass
        whose rows do not fit streams every row again at every level, in
        SEG_WORDS segments double-buffered through the halves of rows_vmem;
        each is masked here, and turned into keys when `keys` unless the
        scores are keys already (`keys_in`). While a row's
        last segment is worked on, the first of row `j + 1` is fetched if
        `live(j + 1)`, or of row `then` after the last row if `then_live`
        (None: nothing follows; the next level may find it done, see `drain`).
        """
        length = get(j, F_LEN)

        def resident(_, c):
            part = rows_vmem.at[pl.ds(pl.multiple_of(j * stride, LANES), ROW_WORDS)]
            if not keys:
                mask_tail(part, length)
            return body(part, length, 0, c)

        segs = jnp.where(streamed, num_segments(j), 0)
        base = state_smem[S_HALF]

        @pl.when((segs > 0) & (state_smem[S_NEXT] != j))
        def _():
            seg_start(j, 0, base)

        state_smem[S_NEXT] = jnp.int32(-1)
        within = j + 1 < nrows
        nxt = jnp.minimum(j + 1, nrows - 1)
        has_next = within & live(nxt)
        if then is not None:
            nxt = jnp.where(within, nxt, then)
            has_next = has_next | (~within & then_live)
        has_next = has_next & (num_segments(nxt) > 0)

        def streamed_seg(seg, c):
            half = jnp.bitwise_and(base + seg, 1)
            seg_copy(j, seg, half).wait()

            @pl.when(seg + 1 < segs)
            def _():
                seg_start(j, seg + 1, 1 - half)

            @pl.when((seg + 1 == segs) & has_next)
            def _():
                seg_start(nxt, 0, 1 - half)
                state_smem[S_NEXT] = nxt

            part = rows_vmem.at[
                pl.ds(pl.multiple_of(half * SEG_WORDS, LANES), SEG_WORDS)
            ]
            seg_len = jnp.minimum(length - seg * SEG_WORDS, SEG_WORDS)
            # Survivors are keys already.
            comp = compacted(j)
            mask_tail(part, seg_len, jnp.where(comp, neg_inf_key, neg_inf_word))
            if keys and not keys_in:

                def to_keys(i):
                    part[pl.ds(i * LANES, LANES)] = score_keys(
                        part[pl.ds(i * LANES, LANES)]
                    )

                plsc.parallel_loop(
                    0,
                    jnp.where(comp, 0, jnp.right_shift(seg_len + LANES - 1, 4)),
                    unroll=8,
                )(to_keys)
            return body(part, seg_len, seg * SEG_WORDS, c)

        carry = lax.fori_loop(0, jnp.where(streamed, 0, 1), resident, carry)
        carry = lax.fori_loop(0, segs, streamed_seg, carry)
        state_smem[S_HALF] = jnp.bitwise_and(base + segs, 1)
        return carry

    def drain(j):
        """Waits out row `j`'s prefetched first segment if `j` is skipped."""

        @pl.when(state_smem[S_NEXT] == j)
        def _():
            seg_copy(j, 0, state_smem[S_HALF]).wait()
            state_smem[S_HALF] = 1 - state_smem[S_HALF]
            state_smem[S_NEXT] = jnp.int32(-1)

    def hist_row(j, carry, *, level, stride, streamed, nrows):
        """Level `level`'s histogram of row `j`; with `compact`, a level > 0
        also compacts a streamed part whose survivors now fit (module
        docstring, 4)."""
        compacting = compact and level > 0
        hist = hist_vmem.at[pl.ds(pl.multiple_of(j * NUM_BUCKETS, LANES), NUM_BUCKETS)]
        if compacting:
            # The keys above the new window: those above the last one, and
            # those of the last level's histogram (still in `hist`) above its
            # pick.
            fresh = streamed & (get(j, F_DONE) == 0) & ~compacted(j)
            pick = get(j, F_PREFIX)
            pick = (
                pick + NUM_BUCKETS // 2 if level == 1 else jnp.bitwise_and(pick, 0xFF)
            )

            def count_above(i, acc):
                h = hist[pl.ds(i * LANES, LANES)]
                h = jnp.where(i * LANES + lane_iota > pick, h, 0)
                return acc + plsc.cumsum(h)[LANES - 1]

            above = plsc.parallel_loop(
                0,
                jnp.where(fresh, NUM_BUCKETS // LANES, 0),
                carry=get(j, F_ABOVE),
            )(count_above)  # pytype: disable=bad-argument-type
            put(j, F_ABOVE, above)
            shrink = fresh & (above + get(j, F_MINE) <= cap)

        def zero(i):
            hist[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(zero)
        if level == 0:

            def segment(part, length, col0, c):
                def body(i):
                    key = part[pl.ds(i * LANES, LANES)]
                    if not keys_in:
                        key = score_keys(key)
                        part[pl.ds(i * LANES, LANES)] = key
                    bucket = jnp.right_shift(key, L0_SHIFT) + NUM_BUCKETS // 2
                    hist_add(hist, bucket, key > neg_inf_key)

                chunks = jnp.right_shift(length + (LANES - 1), 4)
                plsc.parallel_loop(0, chunks, unroll=SCAN_UNROLL)(body)
                return c

            live = jnp.bool_(True)
        else:
            shift, mask = REFINEMENT_LEVELS[level - 1]
            lo_excl, hi_incl = key_window(get(j, F_PREFIX), get(j, F_SHIFT))

            def hist_of(part):
                def body(i):
                    key = part[pl.ds(i * LANES, LANES)]
                    match = (key > lo_excl) & (key <= hi_incl)
                    bucket = jnp.bitwise_and(jnp.right_shift(key, shift), mask)
                    hist_add(hist, bucket, match)

                return body

            def segment(part, length, col0, c):
                chunks = jnp.right_shift(length + (LANES - 1), 4)
                if not compacting:
                    plsc.parallel_loop(0, chunks, unroll=SCAN_UNROLL)(hist_of(part))
                    return c
                plsc.parallel_loop(0, jnp.where(shrink, 0, chunks), unroll=SCAN_UNROLL)(
                    hist_of(part)
                )

                def keep(i, woff):
                    # The window and the keys above it, with their columns;
                    # `shrink` guarantees they fit.
                    key = part[pl.ds(i * LANES, LANES)]
                    kept = key > lo_excl
                    plsc.store_compressed(
                        surv_keys_vmem.at[pl.ds(woff, LANES)], key, mask=kept
                    )
                    plsc.store_compressed(
                        surv_cols_vmem.at[pl.ds(woff, LANES)],
                        col0 + i * LANES + lane_iota,
                        mask=kept,
                    )
                    return woff + plsc.all_reduce_population_count(kept)[0]

                return plsc.parallel_loop(
                    0, jnp.where(shrink, chunks, 0), unroll=SCAN_UNROLL, carry=c
                )(keep)  # pytype: disable=bad-argument-type

            live = get(j, F_DONE) == 0

        def row_live(i):
            return jnp.bool_(True) if level == 0 else get(i, F_DONE) == 0

        @pl.when(live)
        def _():
            kept = for_segments(
                j,
                jnp.int32(0),
                stride=stride,
                streamed=streamed,
                nrows=nrows,
                keys=level > 0,
                body=segment,
                then=0,  # the next level, or the emit, starts at row 0
                live=row_live,
                # unless this level may still compact row 0 (the last row).
                then_live=nrows > 1 if compacting else True,
            )
            if not compacting:
                return

            @pl.when(shrink)
            def _():
                words = _align16(kept)
                mask_tail(surv_keys_vmem, kept, neg_inf_key)
                base = pl.multiple_of(surv_base(j), LANES)

                @pl.when(kept > 0)
                def _():
                    copy_all(
                        (
                            (
                                surv_keys_vmem.at[pl.ds(0, words)],
                                surv_hbm.at[pl.ds(base, words)],
                            ),
                            (
                                surv_cols_vmem.at[pl.ds(0, words)],
                                surv_hbm.at[pl.ds(base + cap, words)],
                            ),
                        )
                    )

                plsc.parallel_loop(0, jnp.right_shift(words, 4), unroll=SCAN_UNROLL)(
                    hist_of(surv_keys_vmem)
                )
                put(j, F_COMP, 1)
                put(j, F_LEN, kept)

        pl.when(~live)(functools.partial(drain, j))
        return carry

    def select(j, level, publish, getf=get):
        """Sums row `j`'s histograms over the ranks (in peer_vmem), picks the
        bucket, and hands `publish(d, fields, bucket)` each rank's new state.
        `getf(j, f)` reads the row's selection state."""
        hb = j * NUM_BUCKETS

        def sum_ranks(i):
            acc = peer_vmem[pl.ds(hb + i * LANES, LANES)]
            for d in range(1, dcp_size):
                acc = acc + peer_vmem[pl.ds(d * rank_words + hb + i * LANES, LANES)]
            glob_vmem[pl.ds(i * LANES, LANES)] = acc

        plsc.parallel_loop(0, NUM_BUCKETS // LANES)(sum_ranks)
        total = scan_glob()
        quota = jnp.int32(k) if level == 0 else getf(j, F_QUOTA)
        bucket = find_bucket(total - quota)
        cum_at = vec_at(glob_vmem, bucket)
        cum_lo = jnp.where(bucket > 0, vec_at(glob_vmem, jnp.maximum(bucket - 1, 0)), 0)
        cnt = cum_at - cum_lo
        quota = quota - (total - cum_at)
        fields = {F_QUOTA: quota}
        if level == 0:
            keep = total <= k
            fields[F_KEEP] = keep.astype(jnp.int32)
            fields[F_PREFIX] = bucket - NUM_BUCKETS // 2
            fields[F_SHIFT] = jnp.int32(L0_SHIFT)
            done = keep | (quota == cnt)
        else:
            fields[F_KEEP] = getf(j, F_KEEP)
            fields[F_PREFIX] = jnp.left_shift(getf(j, F_PREFIX), 8) | bucket
            fields[F_SHIFT] = jnp.int32(REFINEMENT_LEVELS[level - 1][0])
            done = (quota == cnt) | (quota == 0)
        fields[F_DONE] = done.astype(jnp.int32)
        # Each rank's entries in the bucket, and the lower ranks'.
        before = jnp.int32(0)
        for d in range(dcp_size):
            mine = vec_at(peer_vmem, d * rank_words + hb + bucket)
            publish(d, {**fields, F_MINE: mine, F_BEFORE: before}, bucket)
            before = before + mine

    def exchange_owner(level, nrows):
        """The owner of each row sums its histograms and sends back its state.

        hist_shared holds [out | in] x rank x block: `out[d]` this rank's
        histograms of rank d's rows, `in[d]` rank d's histograms of this
        rank's rows; a block holds MAX_ROWS rows per owned subcore and moves
        whole (a remote copy between different offsets needs a static size).
        state_shared is laid out alike, with the states.
        """
        words = nrows * NUM_BUCKETS
        state_words = nrows * STATE_WORDS
        state_rows = MAX_ROWS * STATE_WORDS  # one subcore's slot of a state block
        # Round 1: this subcore's histograms to its rows' owner.
        dst = (
            jnp.where(my_owner == rank, dcp_size + my_owner, my_owner) * block
            + my_slot * rank_words
        )
        pltpu.sync_copy(
            hist_vmem.at[pl.ds(0, words)],
            hist_shared.at[pl.ds(pl.multiple_of(dst, LANES), words)],
        )
        handoff(first=level == 0)

        def owner_picks_all():
            """The owner subcore sums, picks and stages every owned row's states."""
            gather(
                [
                    hist_shared.at[
                        pl.ds((dcp_size + d) * block + my_slot * rank_words, words)
                    ]
                    for d in range(dcp_size)
                ],
                words,
            )

            def row(j, c):
                def publish(d, fields, bucket):
                    del bucket
                    v = jnp.zeros((LANES,), jnp.int32)
                    for i, f in enumerate(STATE_FIELDS):
                        v = jnp.where(lane_iota == i, fields[f], v)
                    v = jnp.where(lane_iota == len(STATE_FIELDS), 1, v)  # updated
                    state_vmem[pl.ds((d * MAX_ROWS + j) * STATE_WORDS, LANES)] = v

                live = jnp.bool_(True) if level == 0 else get(j, F_DONE) == 0

                @pl.when(live)
                def _():
                    select(j, level, publish)

                @pl.when(~live)
                def _():
                    for d in range(dcp_size):
                        state_vmem[pl.ds((d * MAX_ROWS + j) * STATE_WORDS, LANES)] = (
                            jnp.zeros((LANES,), jnp.int32)
                        )

                return c

            lax.fori_loop(0, nrows, row, 0)
            copy_all(
                (
                    state_vmem.at[pl.ds(d * state_rows, state_words)],
                    state_shared.at[
                        pl.ds(
                            pl.multiple_of(
                                jnp.where(d == rank, dcp_size + d, d) * state_block
                                + my_slot * state_rows,
                                LANES,
                            ),
                            state_words,
                        )
                    ],
                )
                for d in range(dcp_size)
            )

        def spread_picks():
            """Every subcore of the owner rank sums, picks and stages its share
            of the owned rows: item i = (slot, j) of the per_owner x nrows owned
            rows goes to subcore i % NUM_SUBCORES. Each writes its rows' states
            where the owner's copy would, and keeps their selection state in
            help_smem, since state_smem only receives it after round 2."""
            items = per_owner * nrows
            mine_n = jnp.right_shift(
                jnp.maximum(items - sub + (NUM_SUBCORES - 1), 0),
                NUM_SUBCORES.bit_length() - 1,
            )

            def help_get(i, f):
                return help_smem[i * NF + f]

            def help_put(i, f, v):
                help_smem[i * NF + f] = v

            def item_rows(i):
                item = sub + NUM_SUBCORES * i
                return lax.div(item, nrows), lax.rem(item, nrows)

            def hist_copies(i):
                slot, j = item_rows(i)
                src_row = slot * rank_words + j * NUM_BUCKETS
                return [
                    pltpu.make_async_copy(
                        hist_shared.at[
                            pl.ds(
                                pl.multiple_of((dcp_size + d) * block + src_row, LANES),
                                NUM_BUCKETS,
                            )
                        ],
                        peer_vmem.at[
                            pl.ds(
                                pl.multiple_of(d * rank_words + i * NUM_BUCKETS, LANES),
                                NUM_BUCKETS,
                            )
                        ],
                        copy_sem,
                    )
                    for d in range(dcp_size)
                ]

            def state_copies(i):
                slot, j = item_rows(i)
                return [
                    pltpu.make_async_copy(
                        state_vmem.at[
                            pl.ds((d * MAX_ROWS + i) * STATE_WORDS, STATE_WORDS)
                        ],
                        state_shared.at[
                            pl.ds(
                                pl.multiple_of(
                                    jnp.where(d == rank, dcp_size + d, d) * state_block
                                    + slot * state_rows
                                    + j * STATE_WORDS,
                                    LANES,
                                ),
                                STATE_WORDS,
                            )
                        ],
                        copy_sem,
                    )
                    for d in range(dcp_size)
                ]

            def for_items(body):
                def loop(i, c):
                    body(i)
                    return c

                lax.fori_loop(0, mine_n, loop, 0)

            def pick(i):
                def publish(d, fields, bucket):
                    del bucket
                    v = jnp.zeros((LANES,), jnp.int32)
                    for lane, f in enumerate(STATE_FIELDS):
                        v = jnp.where(lane_iota == lane, fields[f], v)
                    v = jnp.where(lane_iota == len(STATE_FIELDS), 1, v)  # updated
                    state_vmem[pl.ds((d * MAX_ROWS + i) * STATE_WORDS, LANES)] = v
                    if d == 0:
                        for f in (F_QUOTA, F_KEEP, F_PREFIX, F_DONE):
                            help_put(i, f, fields[f])

                live = jnp.bool_(True) if level == 0 else help_get(i, F_DONE) == 0

                @pl.when(live)
                def _():
                    select(i, level, publish, getf=help_get)

                @pl.when(~live)
                def _():
                    for d in range(dcp_size):
                        state_vmem[pl.ds((d * MAX_ROWS + i) * STATE_WORDS, LANES)] = (
                            jnp.zeros((LANES,), jnp.int32)
                        )

            # Every item's copies in flight at once, both ways: a copy's
            # latency, not its few bytes, is what each one costs.
            for_items(lambda i: [c.start() for c in hist_copies(i)])
            for_items(lambda i: [c.wait() for c in hist_copies(i)])
            for_items(pick)
            for_items(lambda i: [c.start() for c in state_copies(i)])
            for_items(lambda i: [c.wait() for c in state_copies(i)])

        if spread_pick:
            spread_picks()
        else:
            pl.when(my_owner == rank)(owner_picks_all)

        # Round 2: the owners' states back to every rank.
        handoff()
        src = (dcp_size + my_owner) * state_block + my_slot * state_rows
        pltpu.sync_copy(
            state_shared.at[pl.ds(pl.multiple_of(src, LANES), state_words)],
            state_vmem.at[pl.ds(0, state_words)],
        )

        def unpack(j, c):
            v = state_vmem[pl.ds(j * STATE_WORDS, LANES)]

            @pl.when(v[len(STATE_FIELDS)] != 0)
            def _():
                for i, f in enumerate(STATE_FIELDS):
                    put(j, f, v[i])

            return c

        lax.fori_loop(0, nrows, unpack, 0)

    def fill_row():
        def fill(i):
            rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)

        plsc.parallel_loop(0, k // LANES, unroll=4)(fill)

    def write_row(row):
        pltpu.sync_copy(
            rowbuf_vmem.at[pl.ds(0, k)],
            out_hbm.at[pl.ds(pl.multiple_of(row * k, LANES), k)],
        )

    def emit_row(j, carry, *, stride, streamed, nrows):
        """This rank's winners of row `j`, written out."""
        fill_row()
        lo_excl, hi_incl = key_window(get(j, F_PREFIX), get(j, F_SHIFT))
        mine = get(j, F_MINE)
        my_take = jnp.clip(get(j, F_QUOTA) - get(j, F_BEFORE), 0, mine)
        take_all_ties = (get(j, F_KEEP) != 0) | (my_take >= mine)
        gate = jnp.where(take_all_ties, lo_excl, hi_incl)
        whole_bucket = take_all_ties | (my_take <= 0)

        def segment(part, length, col0, c: tuple[jax.Array, jax.Array]):
            chunks = jnp.right_shift(length + (LANES - 1), 4)

            def loops(column, chunks, c):
                """Emits chunks [0, chunks) of `part`, chunk i's columns
                `column(i)`."""

                def emit(i, woff, sel):
                    plsc.store_compressed(
                        rowbuf_vmem.at[pl.ds(woff, LANES)], column(i), mask=sel
                    )
                    return woff + plsc.all_reduce_population_count(sel)[0]

                def emit_whole(i, woff):
                    return emit(i, woff, part[pl.ds(i * LANES, LANES)] > gate)

                woff = plsc.parallel_loop(
                    0,
                    jnp.where(whole_bucket, chunks, 0),
                    unroll=SCAN_UNROLL,
                    carry=c[0],
                )(emit_whole)  # pytype: disable=bad-argument-type

                def emit_ranked(i, cr):
                    woff, rank_in_bucket = cr
                    key = part[pl.ds(i * LANES, LANES)]
                    in_set = key > lo_excl
                    strict = key > hi_incl
                    tie_rank = (
                        plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32))
                        + rank_in_bucket
                    )
                    sel = strict | (in_set & (tie_rank <= my_take))
                    return emit(i, woff, sel), tie_rank[LANES - 1]

                return plsc.parallel_loop(
                    0, jnp.where(whole_bucket, 0, chunks), unroll=4, carry=(woff, c[1])
                )(emit_ranked)

            def part_column(i):
                return col0 + i * LANES + lane_iota

            if not compact:
                return loops(part_column, chunks, c)
            comp = compacted(j)
            c = loops(part_column, jnp.where(comp, 0, chunks), c)
            return loops(
                lambda i: surv_cols_vmem[pl.ds(i * LANES, LANES)],
                jnp.where(comp, chunks, 0),
                c,
            )

        if compact:
            # A compacted part's survivor columns, for `segment`.
            @pl.when(compacted(j) & (get(j, F_LEN) > 0))
            def _():
                words = _align16(get(j, F_LEN))
                pltpu.sync_copy(
                    surv_hbm.at[
                        pl.ds(pl.multiple_of(surv_base(j) + cap, LANES), words)
                    ],
                    surv_cols_vmem.at[pl.ds(0, words)],
                )

        for_segments(
            j,
            (jnp.int32(0), jnp.int32(0)),
            stride=stride,
            streamed=streamed,
            nrows=nrows,
            keys=True,
            body=segment,
            then=None,
            live=lambda i: jnp.bool_(True),
        )
        row = get(j, F_ROW)
        pl.when(row < b)(functools.partial(write_row, row))
        return carry

    def pass_body(row0):
        """One pass: `nrows` rows per subcore, four levels."""

        # Rows per subcore, from the longest row part (on any rank) among the
        # next ROWS_PER_PASS * MAX_ROWS rows: every rank picks the same.
        def longest(i, m):
            return jnp.maximum(
                m, plsc.cummax(bnd_vmem[pl.ds(row0 + i * LANES, LANES)])[LANES - 1]
            )

        stride = plsc.parallel_loop(
            0, ROWS_PER_PASS * MAX_ROWS // LANES, carry=jnp.asarray(0, jnp.int32)
        )(longest)  # pytype: disable=bad-argument-type
        # Up to MAX_ROWS rows per subcore, as the live rows left need. Every
        # pass costs eight latency-bound rounds, so a pass whose rows do not
        # fit tile memory still takes that many and streams them.
        left = num_live - row0
        nrows = jnp.int32(1)
        for r in range(2, MAX_ROWS + 1):
            nrows = nrows + ((r - 1) * ROWS_PER_PASS < left).astype(jnp.int32)
        stride = jnp.maximum(_align16(stride), LANES)
        streamed = nrows * stride > ROW_WORDS
        state_smem[S_HALF] = jnp.int32(0)
        state_smem[S_NEXT] = jnp.int32(-1)

        def fetch(j, c):
            row = row0 + flat + ROWS_PER_PASS * j
            length = jnp.minimum(vec_at(len_vmem, row), n)
            put(j, F_ROW, row)
            put(j, F_LEN, length)
            put(j, F_COMP, 0)
            put(j, F_ABOVE, 0)
            words = _align16(length)

            @pl.when((words > 0) & ~streamed)
            def _():
                pltpu.make_async_copy(
                    scores_hbm.at[pl.ds(pl.multiple_of(row * n, LANES), words)],
                    rows_vmem.at[pl.ds(pl.multiple_of(j * stride, LANES), words)],
                    row_sem,
                ).start()

            return c

        def fetch_wait(j, c):
            words = _align16(get(j, F_LEN))

            @pl.when((words > 0) & ~streamed)
            def _():
                pltpu.make_async_copy(
                    scores_hbm.at[pl.ds(0, words)],
                    rows_vmem.at[pl.ds(0, words)],
                    row_sem,
                ).wait()

            return c

        lax.fori_loop(0, nrows, fetch, 0)
        lax.fori_loop(0, nrows, fetch_wait, 0)
        for level in range(NUM_LEVELS):
            lax.fori_loop(
                0,
                nrows,
                functools.partial(
                    hist_row, level=level, stride=stride, streamed=streamed, nrows=nrows
                ),
                0,
            )
            exchange_owner(level, nrows)
        lax.fori_loop(
            0,
            nrows,
            functools.partial(emit_row, stride=stride, streamed=streamed, nrows=nrows),
            0,
        )
        return row0 + ROWS_PER_PASS * nrows

    row_end = lax.while_loop(lambda r: r < num_live, pass_body, jnp.int32(0))

    post(0)  # nothing more to exchange: let the scalar subcore finish

    # The padding rows after the last pass.
    fill_row()
    first_pad = row_end + flat

    def write_pad(i, c):
        write_row(first_pad + ROWS_PER_PASS * i)
        return c

    num_pad = jnp.right_shift(b - first_pad + (ROWS_PER_PASS - 1), 5)
    lax.fori_loop(0, jnp.maximum(num_pad, 0), write_pad, 0)


def _scalar_body(
    scores_hbm,
    lengths_hbm,
    bounds_hbm,
    after_hbm,
    out_hbm,
    surv_hbm=None,
    *,
    hist_shared,
    state_shared,
    ctrl_shared,
    ctrl_smem,
    v2s_sem,
    s2v_sem,
    send_sems,
    recv_sems,
    dcp_size: int,
    axis_name: str,
    **_,
):
    """Runs the exchange rounds of this core with the same core of the peers.

    A round: wait for the 16 vector subcores to stage their data, send each
    peer its part, wait for every peer's part to arrive, release the subcores.
    A pass runs NUM_LEVELS levels of two rounds.
    """
    del scores_hbm, lengths_hbm, bounds_hbm, after_hbm, out_hbm, surv_hbm
    rank = lax.axis_index(axis_name)
    core = lax.axis_index("core")

    def staged():
        pl.semaphore_wait(v2s_sem, NUM_SUBCORES)

    def ctrl():
        """Waits for the vector subcores' next `post`."""
        staged()
        pltpu.sync_copy(ctrl_shared, ctrl_smem)
        return ctrl_smem[0]

    def send(shared, src_block, dst_block, words, sem):
        """Block `src_block(d)` of `shared` to block `dst_block(d)` of peer d's.

        The peers' copies of a round share one semaphore pair (`sem`: one per
        kind of round), as they all have `words`: no peer starts its next round
        of a kind before every rank has finished this one."""
        copies = []
        for i in range(1, dcp_size):
            d = lax.rem(rank + i, dcp_size)
            copy = pltpu.make_async_remote_copy(
                src_ref=shared.at[pl.ds(src_block(d), words)],
                dst_ref=shared.at[pl.ds(dst_block(d), words)],
                send_sem=send_sems.at[sem],
                recv_sem=recv_sems.at[sem],
                # Other mesh axes (the DCP mesh's TP lanes) stay this device's.
                device_id={axis_name: d},
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait_send()
        for copy in copies:
            copy.wait_recv()
        for i in range(NUM_SUBCORES):
            _signal(s2v_sem, core=core, subcore=i)

    per_owner = NUM_SUBCORES // dcp_size
    block = per_owner * MAX_ROWS * NUM_BUCKETS
    state_block = per_owner * MAX_ROWS * LANES

    def level_rounds(level):
        if level > 0:
            staged()
        # out[d] (this rank's histograms of d's rows) to in[rank] at d.
        send(
            hist_shared,
            lambda d: d * block,
            lambda d: (dcp_size + rank) * block,
            block,
            0,
        )
        staged()
        send(
            state_shared,
            lambda d: d * state_block,
            lambda d: (dcp_size + rank) * state_block,
            state_block,
            1,
        )

    # The vectors post once at the start of every pass (1) and once at the end
    # (0).
    def pass_rounds(_):
        more = ctrl()

        @pl.when(more > 0)
        def _():
            for level in range(NUM_LEVELS):
                level_rounds(level)

        return more

    lax.while_loop(lambda more: more > 0, pass_rounds, jnp.int32(1))


def sparsecore_topk_dcp(
    scores: jax.Array,  # f32[b, n] or i32[b, n] of f32 bits: this rank's parts
    k: int,
    row_lengths: jax.Array,  # i32[b]: this rank's part lengths
    row_bounds: jax.Array,  # i32[b]: equal on every rank, >= every rank's lengths
    *,
    dcp_size: int,
    axis_name: str,
    scheduling_group_id: int | None = None,
    after: jax.Array | None = None,
    spread_pick: bool | None = None,
    keys_in: bool = False,
    compact: bool | None = None,
) -> jax.Array:  # i32[b, k]
    """This rank's share of the exact top-k of rows split over `axis_name`.

    Call inside a `shard_map` over `axis_name`, on every rank with the same `b`,
    `n` and `row_bounds`. Each rank's output row lists the columns of its own
    `scores` row that are in the top-k of the row taken over all ranks, packed
    into a prefix and `-1` padded; ties at the k-th score go to the lower
    ranks. `-inf` scores and columns at or past `row_lengths` are never
    selected. NaNs are unsupported.

    Every rank must run its calls in the same order, since each waits for its
    peers inside the kernel. XLA keeps SparseCore calls that depend on each
    other in program order, but may run independent ones in a different order
    on different ranks, which deadlocks: chain such calls by passing the
    previous call's output as `after` (any array; only its first `LANES`
    words are read as a dependency, never used).

    `keys_in`: `scores` holds `score_keys` of the f32 bits, which the kernel
    compares as read instead of converting each streamed row part again at
    every pass; `-inf` is then `KEY_NEG_INF`.

    `compact` (None reads ``TPU_SC_TOPK_DCP_COMPACT``): streamed parts' later
    levels and emit read their survivors only (module docstring, 4). Same
    output. It costs an HBM scratch output of up to 32 MiB and two tile-memory
    buffers, and is skipped where no part can stream or tile memory has too
    little room left (`_compact_cap`).
    """
    b, n = scores.shape
    if n % LANES:
        raise ValueError(f"{n=} must be a multiple of {LANES}")
    if k % LANES or not 0 < k <= 4096:
        raise ValueError(f"{k=} must be a positive multiple of {LANES}, at most 4096")
    if dcp_size < 2 or NUM_SUBCORES % dcp_size:
        raise ValueError(f"{dcp_size=} must be a power of two in [2, {NUM_SUBCORES}]")
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None or (sc.num_cores, sc.num_subcores) != (NUM_CORES, NUM_SUBCORES):
        raise NotImplementedError(f"needs {NUM_CORES}x{NUM_SUBCORES} SparseCores")

    words = (
        scores
        if scores.dtype == jnp.int32
        else lax.bitcast_convert_type(scores, jnp.int32)
    )
    # A pass reads lengths and bounds up to ROWS_PER_PASS * MAX_ROWS rows on.
    pad = ROWS_PER_PASS * MAX_ROWS + LANES
    lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, pad))
    bounds = jnp.pad(row_bounds.astype(jnp.int32), (0, pad))
    if after is None:
        after = jnp.zeros((LANES,), jnp.int32)
    else:
        after = after.reshape(-1)[:LANES].astype(jnp.int32)

    hist_words = 2 * NUM_SUBCORES * MAX_ROWS * NUM_BUCKETS
    state_words = 2 * NUM_SUBCORES * MAX_ROWS * LANES
    vmesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore", num_cores=NUM_CORES
    )
    smesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=NUM_CORES)
    vmem = pallas_core.CoreMemorySpace(pltpu.MemorySpace.VMEM, vmesh)
    scalar_dma_sems = pallas_core.CoreMemorySpace(pltpu.MemorySpace.SEMAPHORE, smesh)(
        (2,), pltpu.SemaphoreType.DMA.dtype
    )
    scratch_types = dict(
        rows_vmem=vmem((ROW_WORDS,), jnp.int32),
        hist_vmem=vmem((MAX_ROWS * NUM_BUCKETS,), jnp.int32),
        peer_vmem=vmem((dcp_size * MAX_ROWS * NUM_BUCKETS,), jnp.int32),
        glob_vmem=vmem((NUM_BUCKETS + LANES,), jnp.int32),
        rowbuf_vmem=vmem((k + LANES,), jnp.int32),
        state_vmem=vmem((dcp_size * MAX_ROWS * STATE_WORDS,), jnp.int32),
        len_vmem=vmem((b + pad,), jnp.int32),
        bnd_vmem=vmem((b + pad,), jnp.int32),
        ctrl_vmem=vmem((LANES,), jnp.int32),
        state_smem=pallas_core.CoreMemorySpace(pltpu.MemorySpace.SMEM, vmesh)(
            (MAX_ROWS * NF + 2,), jnp.int32
        ),
        hist_shared=pltpu.VMEM_SHARED((hist_words,), jnp.int32),
        state_shared=pltpu.VMEM_SHARED((state_words,), jnp.int32),
        ctrl_shared=pltpu.VMEM_SHARED((LANES,), jnp.int32),
        ctrl_smem=pallas_core.CoreMemorySpace(pltpu.MemorySpace.SMEM, smesh)(
            (LANES,), jnp.int32
        ),
        v2s_sem=pltpu.SemaphoreType.REGULAR @ smesh,
        s2v_sem=pltpu.SemaphoreType.REGULAR @ vmesh,
        send_sems=scalar_dma_sems,
        recv_sems=scalar_dma_sems,
        row_sem=pltpu.SemaphoreType.DMA @ vmesh,
        seg_sems=pallas_core.CoreMemorySpace(pltpu.MemorySpace.SEMAPHORE, vmesh)(
            (2,), pltpu.SemaphoreType.DMA.dtype
        ),
        copy_sem=pltpu.SemaphoreType.DMA @ vmesh,
    )
    if spread_pick is None:
        spread_pick = envs.TPU_SC_TOPK_SPREAD_PICK
    if spread_pick:
        scratch_types["help_smem"] = pallas_core.CoreMemorySpace(
            pltpu.MemorySpace.SMEM, vmesh
        )((MAX_ROWS * NF,), jnp.int32)
    vmem_words = sum(
        math.prod(v.shape)
        for name, v in scratch_types.items()
        if name.endswith("_vmem")
    )
    if vmem_words != _scratch_words(b, k, dcp_size):
        raise AssertionError("_scratch_words no longer matches the scratch")
    if compact is None:
        compact = envs.TPU_SC_TOPK_DCP_COMPACT
    cap = _compact_cap(b, n, k, dcp_size, sc.vmem_capacity_bytes // 4) if compact else 0
    compact = cap > 0
    out_type = [jax.ShapeDtypeStruct((b * k,), jnp.int32)]
    if compact:
        scratch_types["surv_keys_vmem"] = vmem((cap + LANES,), jnp.int32)
        scratch_types["surv_cols_vmem"] = vmem((cap + LANES,), jnp.int32)
        # Scratch the kernel writes and reads back; not used after the call.
        out_type.append(
            jax.ShapeDtypeStruct((ROWS_PER_PASS * MAX_ROWS * 2 * cap,), jnp.int32)
        )
    params = dict(
        b=b,
        n=n,
        k=k,
        dcp_size=dcp_size,
        axis_name=axis_name,
        spread_pick=spread_pick,
        keys_in=keys_in,
        compact=compact,
        cap=cap,
    )
    outs = pl.kernel(
        [
            functools.partial(_vector_body, **params),
            functools.partial(_scalar_body, **params),
        ],
        out_type=tuple(out_type),
        mesh=[vmesh, smesh],
        scratch_types=scratch_types,
        # No collective_id: XLA compiles it to a barrier semaphore it also
        # gives the TensorCore collectives this asynchronous call overlaps.
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        name=(
            f"sc_topk_dcp{'_spread' if spread_pick else ''}{'_cmp' if compact else ''}"
            f"_b{b}_n{n}_k{k}_d{dcp_size}"
        ),
        # pyrefly: ignore[bad-argument-count]
    )(words.reshape(-1), lengths, bounds, after)
    out = outs[0]
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    # pl.kernel and set_xla_metadata are untyped upstream; both return the
    # out_type array here.
    return cast(jax.Array, out).reshape(b, k)

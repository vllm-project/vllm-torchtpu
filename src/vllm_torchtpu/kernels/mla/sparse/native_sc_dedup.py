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
"""De-duplicated SparseCore KV gather for uncapped DCP sparse-MLA prefill.

The skip-dead gather (`native_sc_gather.dsa_gather_native_sc(skip_dead=True)`)
reads every live (query, slot) row from HBM, although neighbouring queries
select mostly the same rows. Here each group of `GROUP_TOKENS` queries reads
the union of its live rows from HBM once, into its SparseCore's Spmem, and
the per-query staging rows are then copied out of Spmem. The staging buffer
the attention reads is the same, row for row, as the skip-dead gather's.

Two kernels:

- `prepare_dedup_plan` (once per attention call, for all its chunks) maps
  every live entry of the stream-marked row list to its row in its group's
  union, and writes each group's union rows and size. A group whose union
  exceeds `2 * cap` is gathered from HBM, as the skip-dead gather does.
- `dsa_gather_dedup_sc` gathers one chunk: each SparseCore serves every
  other group, its Spmem holding two groups' unions of up to `cap` rows
  ("small") or one of up to `2 * cap` ("big"). Per group, its subcores copy
  each query's live streams out of Spmem (or HBM), fill a free buffer with
  the next group's union (HBM -> VMEM -> Spmem; the first reads issued before
  the copies, or all of them after the copies when a big union leaves no
  buffer free), and meet.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as G
from vllm_torchtpu.kernels.sparse_core import core_map_helper

NUM_CORES = G.NUM_CORES
NUM_SUBCORES = G.NUM_SUBCORES
LANES = G.NUM_LANES
ATOM = G.OCCURRENCES_PER_ATOM
STREAMS = ATOM // LANES
# Queries whose live rows share one union.
GROUP_TOKENS = 16
# Union rows of a small group (a big one holds up to twice it). A
# SparseCore's 2^21 words of memory hold its subcores' VMEM (16 * ~60K
# words) and two small groups' rows (2 * 3840 * 144 words).
DEDUP_CAP = 3840
# The plan's row table, per subcore: 2^SET_BITS sets of WAYS entries, a row's
# set its low SET_BITS bits. A row that finds its set full is stored in the
# union again when it recurs; a direct-mapped table (one way) evicts, and a
# recurring pair of rows in one set then re-enters the union at every query
# (measured: over half the bench's groups past the cap).
SET_BITS = 13
WAYS = 4
# A table word packs (group stamp, row >> SET_BITS, union position) so one
# store updates an entry whole: rows below 2^(SET_BITS + KEY_BITS), union
# positions below 2^POS_BITS. Stamps run 1..STAMP_PERIOD (0: the cleared
# table), the table cleared again after each STAMP_PERIOD groups.
POS_BITS = 13
KEY_BITS = 14
STAMP_PERIOD = (1 << (31 - POS_BITS - KEY_BITS)) - 1
# The gather's per-subcore VMEM grows with the chunk (its groups' union
# pieces and sizes), the plan's with topk (two groups' row lists); the
# memory budgets above hold at 256-token chunks of a 2048-slot top-k.
MAX_CHUNK_TOKENS = 256
MAX_TOPK = 2048
OVERFLOW = -1
RING = 4
# Fill pipeline: slots of 16 union rows per subcore; a stream's rows reach
# Spmem FILL_LAG streams after its HBM reads.
FILL_SLOTS = 4
FILL_LAG = FILL_SLOTS  # a whole number of rounds of FILL_SLOTS ticks


def dedup_supported(
    num_tokens: int, topk: int, chunk_tokens: int, cap: int, num_rows: int
) -> bool:
    """Whether the de-dup gather serves chunks of this geometry, over a cache
    of `num_rows` rows."""
    return (
        num_tokens % chunk_tokens == 0
        and chunk_tokens <= MAX_CHUNK_TOKENS
        and topk <= MAX_TOPK
        and num_rows <= 1 << (SET_BITS + KEY_BITS)
        # each core serves an even number of groups (two Spmem buffers)
        and chunk_tokens % (GROUP_TOKENS * NUM_CORES * 2) == 0
        # each subcore takes whole ring rounds of atoms of every query
        and topk % (NUM_SUBCORES * ATOM) == 0
        and GROUP_TOKENS * topk // (NUM_SUBCORES * ATOM) % (2 * RING) == 0
        and cap % (NUM_SUBCORES * LANES) == 0
        and 2 * cap <= 1 << POS_BITS
    )


def _prep_kernel(
    idx_hbm,
    kv_hbm,
    off_hbm,
    uni_hbm,
    meta_hbm,
    *,
    tab,
    way_vmem,
    row_vmem,
    seen_vmem,
    cnt_vmem,
    base_vmem,
    kv_vmem,
    lin_vmem,
    out_vmem,
    meta_vmem,
    in_sem,
    num_groups: int,
    topk: int,
    cap: int,
    num_owners: int,
    big: bool,
):
    owner = lax.axis_index(("core", "subcore"))
    sets = 1 << SET_BITS
    table = WAYS * sets
    pos_mask = (1 << POS_BITS) - 1
    iota = lax.iota(jnp.int32, LANES)
    # A group's union rows: up to 2 * cap, dealt in pieces of a big union's.
    max_rows = 2 * cap
    per_sub = max_rows // NUM_SUBCORES
    # Largest union kept in Spmem; past it the group is gathered from HBM.
    limit = max_rows if big else cap

    def clear():
        @plsc.parallel_loop(0, table // LANES, unroll=8)
        def _clear(i):
            tab[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

    rows_per_group = GROUP_TOKENS * topk

    def group_q0(n):
        return (owner + n * num_owners) * GROUP_TOKENS

    def rows_in(n, slot):
        """Group n's row lists (contiguous in HBM) into rows buffer `slot`."""
        return (
            pltpu.make_async_copy(
                idx_hbm.at[pl.ds(group_q0(n) * topk, rows_per_group)],
                row_vmem.at[pl.ds(slot * rows_per_group, rows_per_group)],
                in_sem.at[slot],
            ),
            pltpu.make_async_copy(
                kv_hbm.at[pl.ds(group_q0(n), GROUP_TOKENS)],
                kv_vmem.at[pl.ds(slot * 2 * LANES, GROUP_TOKENS)],
                in_sem.at[slot],
            ),
        )

    own = jnp.where(owner < num_groups, (num_groups - 1 - owner) // num_owners + 1, 0)

    @pl.when(own > 0)
    def _first():
        for cp in rows_in(0, 0):
            cp.start()

    def group(n, carry):
        slot = n % 2
        g = owner + n * num_owners
        q0 = group_q0(n)
        # A table word: (stamp, row >> SET_BITS, union position); stamp 0
        # (the cleared table) matches no group.
        pl.when(n % STAMP_PERIOD == 0)(clear)
        stamp = n % STAMP_PERIOD + 1

        @pl.when(n + 1 < own)
        def _next():
            for cp in rows_in(n + 1, 1 - slot):
                cp.start()

        for cp in rows_in(n, slot):
            cp.wait()

        def tag(e):
            return (stamp << KEY_BITS) | lax.shift_right_logical(e, SET_BITS)

        def query(q, cnt):
            base = slot * rows_per_group + q * topk
            kv = kv_vmem[pl.ds(slot * 2 * LANES + q, LANES)][0]
            nvec = (kv + LANES - 1) // LANES

            # Pass 1: which live slots the group already holds (a query's rows
            # are distinct, so no slot of this query can be among them twice).
            @plsc.parallel_loop(0, nvec, unroll=4)
            def _probe(v):
                e = row_vmem[pl.ds(base + v * LANES, LANES)]
                live = v * LANES + iota < kv
                key = tag(e)
                found = jnp.full((LANES,), -1, jnp.int32)
                free = jnp.full((LANES,), -1, jnp.int32)
                for way in reversed(range(WAYS)):
                    t = plsc.load_gather(
                        tab, [way * sets + (e & (sets - 1))], mask=live
                    )
                    found = jnp.where(
                        lax.shift_right_logical(t, POS_BITS) == key, t & pos_mask, found
                    )
                    stale = lax.shift_right_logical(t, POS_BITS + KEY_BITS) != stamp
                    free = jnp.where(stale, way, free)
                seen = live & (found >= 0)
                seen_vmem[pl.ds(v * LANES, LANES)] = jnp.where(seen, found, -1)
                way_vmem[pl.ds(v * LANES, LANES)] = free
                new = plsc.all_reduce_population_count(live & jnp.logical_not(seen))
                plsc.store_scatter(
                    cnt_vmem, [jnp.full((LANES,), v)], new, mask=iota == 0
                )

            # Each vector's first new union position.
            def prefix(i, run):
                c = cnt_vmem[pl.ds(i * LANES, LANES)]
                incl = plsc.cumsum(jnp.where(i * LANES + iota < nvec, c, 0))
                base_vmem[pl.ds(i * LANES, LANES)] = run + incl - c
                return run + incl[LANES - 1]

            total = lax.fori_loop(0, (nvec + LANES - 1) // LANES, prefix, cnt)

            # Pass 2: place the new rows, rewrite every live slot as its row's
            # union position (pad lanes 0).
            @plsc.parallel_loop(0, nvec, unroll=4)
            def _place(v):
                e = row_vmem[pl.ds(base + v * LANES, LANES)]
                live = v * LANES + iota < kv
                old = seen_vmem[pl.ds(v * LANES, LANES)]
                new = live & (old < 0)
                first = plsc.load_gather(base_vmem, [jnp.full((LANES,), v)])
                pos = first - 1 + plsc.cumsum(new.astype(jnp.int32))
                # The first stale way of the row's set, as probed (two new rows
                # of one set may pick the same way: the later store wins and
                # the other row is just not found again).
                way = way_vmem[pl.ds(v * LANES, LANES)]
                plsc.store_scatter(
                    tab,
                    [jnp.maximum(way, 0) * sets + (e & (sets - 1))],
                    (tag(e) << POS_BITS) | (pos & pos_mask),
                    mask=new & (way >= 0),
                )
                row_vmem[pl.ds(base + v * LANES, LANES)] = jnp.where(
                    old >= 0, old, jnp.where(new, pos, 0)
                )
                plsc.store_scatter(lin_vmem, [pos], e, mask=new & (pos < limit))

            return total

        # A group past the limit is gathered from HBM and its entries are
        # never read: stop at the query that crosses it.
        _, cnt = lax.while_loop(
            lambda qc: (qc[0] < GROUP_TOKENS) & (qc[1] <= limit),
            lambda qc: (qc[0] + 1, query(qc[0], qc[1])),
            (jnp.int32(0), jnp.int32(0)),
        )
        overflow = cnt > limit

        @pl.when(jnp.logical_not(overflow))
        def _entries():
            pltpu.sync_copy(
                row_vmem.at[pl.ds(slot * rows_per_group, rows_per_group)],
                off_hbm.at[pl.ds(q0 * topk, rows_per_group)],
            )

        @pl.when(jnp.logical_not(overflow) & (cnt > 0))
        def _union():
            # Pad the last stream with a row of the union (read, never used),
            # then deal the streams subcore-major: stream s = 16 * i + k is
            # subcore k's i-th, so each subcore loads one contiguous piece.
            last = (cnt - 1) // LANES * LANES
            first = lin_vmem[pl.ds(0, LANES)][0]
            lin_vmem[pl.ds(last, LANES)] = jnp.where(
                last + iota < cnt, lin_vmem[pl.ds(last, LANES)], first
            )

            def deal(s, c):
                dst = (s % NUM_SUBCORES) * per_sub + (s // NUM_SUBCORES) * LANES
                out_vmem[pl.ds(dst, LANES)] = lin_vmem[pl.ds(s * LANES, LANES)]
                return c

            lax.fori_loop(0, (cnt + LANES - 1) // LANES, deal, 0)
            pltpu.sync_copy(out_vmem, uni_hbm.at[pl.ds(g * max_rows, max_rows)])

        meta_vmem[...] = jnp.full(
            (LANES,), jnp.where(overflow, OVERFLOW, cnt), jnp.int32
        )
        pltpu.sync_copy(meta_vmem, meta_hbm.at[pl.ds(g * LANES, LANES)])
        return carry

    lax.fori_loop(0, own, group, 0)


@functools.partial(jax.jit, static_argnames=("topk", "num_rows", "cap", "big"))
def prepare_dedup_plan(
    indices: jax.Array,
    kv_lens: jax.Array,
    *,
    topk: int,
    num_rows: int,
    cap: int = DEDUP_CAP,
    big: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each group's union of live rows, and every live entry's place in it.

    `indices`: i32[T * topk], the skip-dead gather's row list (prefix-packed
    rows, whole dead 16-slot streams `DEAD_STREAM`); `kv_lens`: i32[T], live
    slots per token; `num_rows`: rows in the cache.

    Returns `(entries, union, meta)`. `entries`, i32[T * topk] in place of
    `indices`: a live slot's union row, 0 on a live stream's pad lanes, dead
    streams unchanged; unwritten for a group whose union exceeds `2 * cap`
    (`cap` without `big`; gathered from `indices`). `union`,
    i32[T / 16 * 2 * cap]: each group's rows, 16-row streams dealt
    subcore-major. `meta`, i32[T / 16 * 16]: each group's union size
    broadcast, `OVERFLOW` past that limit.
    """
    num_tokens = kv_lens.shape[0]
    if indices.shape != (num_tokens * topk,) or num_tokens % GROUP_TOKENS:
        raise ValueError(f"indices {indices.shape} for {num_tokens} tokens of {topk}")
    if 2 * cap > 1 << POS_BITS or cap % (NUM_SUBCORES * LANES):
        raise ValueError(
            f"cap {cap} must be a multiple of 256 up to {1 << (POS_BITS - 1)}"
        )
    num_groups = num_tokens // GROUP_TOKENS
    num_owners = NUM_CORES * NUM_SUBCORES
    if num_rows > 1 << (SET_BITS + KEY_BITS):
        raise ValueError(f"{num_rows} cache rows exceed the plan table's row keys")
    mesh = plsc.VectorSubcoreMesh(
        num_cores=NUM_CORES,
        num_subcores=NUM_SUBCORES,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    vmem = pltpu.VMEM
    return core_map_helper.kernel(
        functools.partial(
            _prep_kernel,
            num_groups=num_groups,
            topk=topk,
            cap=cap,
            num_owners=num_owners,
            big=big,
        ),
        out_type=(
            jax.ShapeDtypeStruct((num_tokens * topk,), jnp.int32),
            jax.ShapeDtypeStruct((num_groups * 2 * cap,), jnp.int32),
            jax.ShapeDtypeStruct((num_groups * LANES,), jnp.int32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        scratch_types={
            "tab": vmem((WAYS << SET_BITS,), jnp.int32),
            "way_vmem": vmem((topk,), jnp.int32),
            "row_vmem": vmem((2 * GROUP_TOKENS * topk,), jnp.int32),
            "seen_vmem": vmem((topk,), jnp.int32),
            "cnt_vmem": vmem((topk // LANES + LANES,), jnp.int32),
            "base_vmem": vmem((topk // LANES + LANES,), jnp.int32),
            "kv_vmem": vmem((4 * LANES,), jnp.int32),
            "lin_vmem": vmem((2 * cap + 2 * LANES,), jnp.int32),
            "out_vmem": vmem((2 * cap,), jnp.int32),
            "meta_vmem": vmem((LANES,), jnp.int32),
            "in_sem": pltpu.SemaphoreType.DMA((2,)),
        },
        mesh=mesh,
        name=f"sc_mla_dedup_plan_k{topk}_cap{cap}",
    )(indices, kv_lens.astype(jnp.int32))


def _gather_kernel(
    nope_hbm,
    rope_hbm,
    idx_hbm,
    ent_hbm,
    uni_hbm,
    meta_hbm,
    chunk_hbm,
    nope_out,
    rope_out,
    *,
    spm_nope,
    spm_rope,
    meta_vmem,
    chunk_vmem,
    uni_vmem,
    idx_vmem,
    fill_nope,
    fill_rope,
    ring_nope,
    ring_rope,
    ring_rope_out,
    idx_sem,
    uni_sem,
    fill_sem,
    hbm_sem,
    spm_read_sem,
    out_sem,
    groups: int,
    topk: int,
    cap: int,
    rope_words: int,
):
    core = lax.axis_index("core")
    k = lax.axis_index("subcore")
    # Union pieces and fills are sized for a big group (2 * cap rows).
    per_sub = 2 * cap // NUM_SUBCORES
    fill_streams = per_sub // LANES
    atoms = GROUP_TOKENS * topk // ATOM // NUM_SUBCORES  # per subcore per group
    per_query = topk // ATOM // NUM_SUBCORES  # atoms per query per subcore
    my_groups = groups // NUM_CORES
    rope_rows = G.PACKED_OUT_ROWS

    def local_group(j):
        return 2 * j + core

    # The chunk index arrives as an operand, so every chunk shares one kernel.
    pltpu.sync_copy(chunk_hbm, chunk_vmem)
    first_group = chunk_vmem[pl.ds(0, LANES)][0] * groups
    # Group metas of this chunk, and this subcore's union piece of each of
    # this core's groups.
    pltpu.sync_copy(meta_hbm.at[pl.ds(first_group * LANES, groups * LANES)], meta_vmem)
    uni_cps = [
        pltpu.make_async_copy(
            uni_hbm.at[
                pl.ds((first_group + local_group(j)) * 2 * cap + k * per_sub, per_sub)
            ],
            uni_vmem.at[pl.ds(j * per_sub, per_sub)],
            uni_sem.at[0],
        )
        for j in range(my_groups)
    ]
    for cp in uni_cps:
        cp.start()

    def size_of(j):
        return meta_vmem[pl.ds(local_group(j) * LANES, LANES)][0]

    def my_streams(j):
        streams = (jnp.maximum(size_of(j), 0) + LANES - 1) // LANES
        return jnp.maximum(streams - k + NUM_SUBCORES - 1, 0) // NUM_SUBCORES

    def n_any(j):
        """Group j's union rows held in Spmem (0 when it overflowed)."""
        return jnp.maximum(size_of(j), 0)

    def is_big(j):
        """Group j's union takes both Spmem buffers."""
        return size_of(j) > cap

    def spm_base(j, sb):
        """First Spmem row of group j's union: buffer sb, or 0 when big."""
        return jnp.where(is_big(j), 0, sb * cap)

    def atom_entry(j, a):
        """Chunk-relative first entry of this subcore's atom `a` of group j."""
        # Column m * 16 + (k + q) % 16: every subcore takes every query's
        # atoms, rotated so the dead tail atoms spread over the subcores.
        q = a // per_query
        col = (a % per_query) * NUM_SUBCORES + (k + q) % NUM_SUBCORES
        return (local_group(j) * GROUP_TOKENS + q) * topk + col * ATOM

    def idx_copies(j, ib, src):
        base = first_group * GROUP_TOKENS * topk
        return [
            pltpu.make_async_copy(
                src.at[pl.ds(base + atom_entry(j, a), ATOM)],
                idx_vmem.at[pl.ds((ib * atoms + a) * ATOM, ATOM)],
                idx_sem.at[ib],
            )
            for a in range(atoms)
        ]

    def start_idx(j, ib):
        """Group j's atoms' entries, or its physical rows when it overflowed."""
        overflow = size_of(j) == OVERFLOW
        for src, when in ((idx_hbm, overflow), (ent_hbm, jnp.logical_not(overflow))):

            @pl.when(when)
            def _start(src=src):
                for cp in idx_copies(j, ib, src):
                    cp.start()

    def wait_idx(j, ib):
        for cp in idx_copies(j, ib, ent_hbm):
            cp.wait()

    def fill_reads(j, f, slot):
        """Fill stream f of group j (union rows [16 s, 16 s + 16), s = 16 f + k):
        its HBM reads into fill slot `slot` (= f % FILL_SLOTS)."""
        rows = uni_vmem[pl.ds(j * per_sub + f * LANES, LANES)]
        return (
            pltpu.make_async_copy(
                nope_hbm.at[rows], fill_nope.at[slot], fill_sem.at[slot]
            ),
            pltpu.make_async_copy(
                rope_hbm.at[rows], fill_rope.at[slot], fill_sem.at[slot]
            ),
        )

    def fill_tick(j, base, n, t, slot):
        """Step t of group j's fill pipeline (t may be traced; `slot` = t %
        FILL_SLOTS is a Python int): copy stream t - LAG's rows (read LAG
        ticks ago) into Spmem from row `base`, then issue stream t's reads
        into the slot it freed."""
        lag = t - FILL_LAG
        lag_slot = (slot - FILL_LAG) % FILL_SLOTS

        @pl.when((t >= FILL_LAG) & (lag < n))
        def _move():
            for cp in fill_reads(j, lag, lag_slot):
                cp.wait()
            # Synchronous: VMEM -> Spmem copies are only waited this way.
            dst = pl.ds(
                pl.multiple_of(base + (lag * NUM_SUBCORES + k) * LANES, LANES),
                LANES,
            )
            pltpu.sync_copy(fill_nope.at[lag_slot], spm_nope.at[dst])
            pltpu.sync_copy(fill_rope.at[lag_slot], spm_rope.at[dst])

        @pl.when((t < fill_streams) & (t < n))
        def _issue():
            for cp in fill_reads(j, t, slot):
                cp.start()

    # Ticks run in rounds of FILL_SLOTS (a traced loop: slots stay Python
    # ints, and the program stays small, which shortens each call's start).
    fill_rounds = pl.cdiv(fill_streams + FILL_LAG, FILL_SLOTS)

    def fill_ticks(j, base, n, first_round, last_round):
        def one_round(r, carry):
            for slot in range(FILL_SLOTS):
                fill_tick(j, base, n, r * FILL_SLOTS + slot, slot)
            return carry

        # Rounds past this subcore's n streams (and their lag) do nothing.
        last_round = jnp.minimum(last_round, pl.cdiv(n + FILL_LAG, FILL_SLOTS))
        lax.fori_loop(first_round, last_round, one_round, 0)

    def fill_now(j, base):
        fill_ticks(j, base, my_streams(j), 0, fill_rounds)

    def expand(j, ib, src_nope, src_rope, in_sem, row_base):
        """Copy each of this subcore's atoms' live streams out of `src` (its
        entries + `row_base`)."""

        def entry_rows(a, stream):
            return idx_vmem[pl.ds((ib * atoms + a) * ATOM + stream * LANES, LANES)]

        def rows(a, stream):
            return entry_rows(a, stream) + row_base

        def live_mask(a):
            last = jnp.minimum(a, atoms - 1)
            mask = jnp.int32(0)
            for stream in range(STREAMS):
                live = entry_rows(last, stream)[0] != G.DEAD_STREAM
                mask = mask | jnp.where(live, jnp.int32(1 << stream), 0)
            return jnp.where(a < atoms, mask, 0)

        def reads(a, slot):
            for stream in range(STREAMS):
                r = rows(a, stream)
                lanes = pl.ds(stream * LANES, LANES)
                yield (
                    1 << stream,
                    (
                        pltpu.make_async_copy(
                            src_nope.at[r], ring_nope.at[slot, lanes], in_sem.at[slot]
                        ),
                        pltpu.make_async_copy(
                            src_rope.at[r], ring_rope.at[slot, lanes], in_sem.at[slot]
                        ),
                    ),
                )

        def act_reads(a, slot, mask, start):
            for bit, cps in reads(a, slot):

                @pl.when(mask & bit != 0)
                def _act(cps=cps):
                    for cp in cps:
                        cp.start() if start else cp.wait()

        def writes(a, slot):
            e0 = atom_entry(j, a)
            return (
                pltpu.make_async_copy(
                    ring_nope.at[slot], nope_out.at[pl.ds(e0, ATOM)], out_sem.at[slot]
                ),
                pltpu.make_async_copy(
                    ring_rope_out.at[slot],
                    rope_out.at[pl.ds(e0 // ATOM * rope_rows, rope_rows)],
                    out_sem.at[slot],
                ),
            )

        def act_writes(a, slot, mask, start):
            @pl.when(mask != 0)
            def _act():
                for cp in writes(a, slot):
                    cp.start() if start else cp.wait()

        def pack_rope(slot):
            # `native_sc_gather._window_kernel`'s packed-out transpose.
            for row in range(G.QUADS_PER_ATOM):
                data = G.transpose_quad(
                    [
                        ring_rope[slot, row * G.ROPE_PACKING + t, :]
                        for t in range(G.ROPE_PACKING)
                    ]
                )
                out_row = row % rope_rows
                first_word = row // rope_rows * G.QUAD_ROPE_WORDS
                for band in range(G.QUAD_ROPE_WORDS // rope_words):
                    ring_rope_out[
                        slot, out_row, pl.ds(first_word + band * rope_words, rope_words)
                    ] = data[band]

        masks = [live_mask(a) for a in range(RING - 1)] + [jnp.int32(0)]
        for a in range(RING - 1):
            act_reads(a, a, masks[a], True)

        # One fori step = one ring round: ring slots are Python ints.
        unroll = RING
        steps = atoms // unroll

        def step(s, carry):
            masks = list(carry)
            for u in range(unroll):
                a = s * unroll + u
                slot = u % RING
                ahead = a + RING - 1
                ahead_slot = (slot + RING - 1) % RING
                prev = masks[ahead_slot]

                @pl.when((ahead < atoms) & (ahead >= RING))
                def _reuse(ahead=ahead, ahead_slot=ahead_slot, prev=prev):
                    act_writes(ahead - RING, ahead_slot, prev, False)

                new = live_mask(ahead)
                act_reads(jnp.minimum(ahead, atoms - 1), ahead_slot, new, True)
                masks[ahead_slot] = jnp.where(ahead < atoms, new, prev)
                act_reads(a, slot, masks[slot], False)
                pl.when(masks[slot] != 0)(functools.partial(pack_rope, slot))
                act_writes(a, slot, masks[slot], True)
            return tuple(masks)

        masks = lax.fori_loop(0, steps, step, tuple(masks))
        for slot in range(RING):
            act_writes(atoms - RING + slot, slot, masks[slot], False)

    def expand_group(j, ib, base):
        """Copy group j's live streams out of Spmem from row `base`, or out of
        HBM when it overflowed."""
        overflow = size_of(j) == OVERFLOW
        pl.when(overflow)(lambda: expand(j, ib, nope_hbm, rope_hbm, hbm_sem, 0))
        pl.when(jnp.logical_not(overflow))(
            lambda: expand(j, ib, spm_nope, spm_rope, spm_read_sem, base)
        )

    def serve(j, ib, sb, nsb, overlap):
        """Expand group j (Spmem buffer sb, both when big) and fill group
        j + 1 (buffer nsb, both when big): around the expansion when
        `overlap`, its first FILL_LAG streams' HBM reads issued before it and
        the Spmem copies after (copies into Spmem issued among the ring's
        Spmem reads hang); otherwise after it, once every subcore is done
        reading group j's rows."""
        jn = jnp.minimum(j + 1, my_groups - 1)
        n = jnp.where(j + 1 < my_groups, my_streams(jn), 0)
        nbase = spm_base(jn, nsb)
        lag_rounds = FILL_LAG // FILL_SLOTS
        n_during = jnp.where(overlap, n, 0)
        fill_ticks(j + 1, nbase, n_during, 0, lag_rounds)
        expand_group(j, ib, spm_base(j, sb))
        fill_ticks(j + 1, nbase, n_during, lag_rounds, fill_rounds)

        @pl.when(jnp.logical_not(overlap) & (n_any(jn) > 0) & (j + 1 < my_groups))
        def _fill_after():
            pl.when(size_of(j) != OVERFLOW)(plsc.subcore_barrier)
            fill_ticks(j + 1, nbase, n, 0, fill_rounds)

    start_idx(0, 0)
    for cp in uni_cps:
        cp.wait()
    fill_now(0, 0)
    plsc.subcore_barrier()

    def group(j, sb):
        # Index buffers alternate by group; `sb` is group j's Spmem buffer
        # when its union is small (traced: one loop body keeps the program
        # under the SparseCore's instruction limit).
        ib = j % 2

        @pl.when(j + 1 < my_groups)
        def _next():
            start_idx(j + 1, 1 - ib)

        wait_idx(j, ib)
        jn = jnp.minimum(j + 1, my_groups - 1)
        # Group j + 1 fills during group j's expansion unless one of them is
        # big (an overflowed group j holds no buffer).
        overflow = size_of(j) == OVERFLOW
        overlap = (
            (j + 1 >= my_groups) | overflow | jnp.logical_not(is_big(j) | is_big(jn))
        )
        nsb = jnp.where(overlap & jnp.logical_not(overflow), 1 - sb, 0)
        serve(j, ib, sb, nsb, overlap)
        # The meeting publishes group j + 1's union and frees group j's
        # buffer for a later fill: needless when neither group uses Spmem.
        hbm_only = overflow & ((j + 1 >= my_groups) | (size_of(jn) == OVERFLOW))
        pl.when(jnp.logical_not(hbm_only))(plsc.subcore_barrier)
        return nsb

    lax.fori_loop(0, my_groups, group, jnp.int32(0))


@functools.partial(jax.jit, static_argnames=("chunk", "chunk_tokens", "topk", "cap"))
def dsa_gather_dedup_sc(
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    indices: jax.Array,
    entries: jax.Array,
    union: jax.Array,
    meta: jax.Array,
    *,
    chunk: int,
    chunk_tokens: int,
    topk: int,
    cap: int = DEDUP_CAP,
) -> tuple[jax.Array, jax.Array]:
    """Chunk `chunk`'s gathered rows from `prepare_dedup_plan`'s plan of the
    stream-marked rows `indices` (i32[T * topk], the plan's input).

    Returns what `dsa_gather_native_sc(..., skip_dead=True, packed_rope=True,
    packed_out=True)` returns for the chunk's stream-marked rows: u32[chunk_tokens
    * topk, 128] NOPE rows and the packed gathered rope, every live stream's
    rows written, dead streams' rows left unwritten.
    """
    rope_words = G.PACKED_ROPE_WORDS
    nope = nope_cache.reshape(-1, 128)
    rope = rope_cache.reshape(-1, rope_words)
    if rope.shape[0] != nope.shape[0]:
        raise ValueError("the de-dup gather reads a packed rope cache")
    if not dedup_supported(
        entries.shape[0] // topk, topk, chunk_tokens, cap, nope.shape[0]
    ):
        raise ValueError(f"no de-dup gather for {chunk_tokens}-token chunks of {topk}")
    groups = chunk_tokens // GROUP_TOKENS
    out_size = chunk_tokens * topk
    atoms = GROUP_TOKENS * topk // ATOM // NUM_SUBCORES
    per_sub = 2 * cap // NUM_SUBCORES
    vmem, shared = pltpu.VMEM, pltpu.VMEM_SHARED
    mesh = plsc.VectorSubcoreMesh(
        num_cores=NUM_CORES,
        num_subcores=NUM_SUBCORES,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def body(
        nope_r, rope_r, idx_r, ent_r, uni_r, meta_r, chunk_r, nope_o, rope_o, **scr
    ):
        _gather_kernel(
            nope_r,
            rope_r,
            idx_r,
            ent_r,
            uni_r,
            meta_r,
            chunk_r,
            nope_o,
            rope_o,
            **scr,
            groups=groups,
            topk=topk,
            cap=cap,
            rope_words=rope_words,
        )

    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct(
                (out_size // ATOM * G.PACKED_OUT_ROWS, 128), jnp.uint32
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types={
            "spm_nope": shared((2 * cap, 128), jnp.uint32),
            "spm_rope": shared((2 * cap, rope_words), jnp.uint32),
            "meta_vmem": vmem((groups * LANES,), jnp.int32),
            "chunk_vmem": vmem((LANES,), jnp.int32),
            "uni_vmem": vmem((groups // NUM_CORES * per_sub,), jnp.int32),
            "idx_vmem": vmem((2 * atoms * ATOM,), jnp.int32),
            "fill_nope": vmem((FILL_SLOTS, LANES, 128), jnp.uint32),
            "fill_rope": vmem((FILL_SLOTS, LANES, rope_words), jnp.uint32),
            "ring_nope": vmem((RING, ATOM, 128), jnp.uint32),
            "ring_rope": vmem((RING, ATOM, rope_words), jnp.uint32),
            "ring_rope_out": vmem((RING, G.PACKED_OUT_ROWS, 128), jnp.uint32),
            "idx_sem": pltpu.SemaphoreType.DMA((2,)),
            "uni_sem": pltpu.SemaphoreType.DMA((1,)),
            "fill_sem": pltpu.SemaphoreType.DMA((FILL_SLOTS,)),
            "hbm_sem": pltpu.SemaphoreType.DMA((RING,)),
            "spm_read_sem": pltpu.SemaphoreType.DMA((RING,)),
            "out_sem": pltpu.SemaphoreType.DMA((RING,)),
        },
        mesh=mesh,
        name=f"sc_mla_dedup_gather_t{chunk_tokens}_k{topk}_cap{cap}",
    )(nope, rope, indices, entries, union, meta, jnp.full((LANES,), chunk, jnp.int32))

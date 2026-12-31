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
"""Hy4-Flash DSA verify windows' selected KV groups, compacted on the
SparseCores.

The TensorCore attention (`mla.py`) streams every KV block a query block
covers and masks the groups IndexPool did not select. A verify window's
`1 + K` queries select at most 512 groups each, but scattered over the whole
context, so at 32k tokens the window reads 64 blocks of 512 for about 8 of
selected tokens. Here the SparseCores copy the union of each window's
selections into compact pages laid out like the caches, and the verify call
attends over those instead: compact group `k` holds the 4 tokens of the
`k`-th group of the union, the window's own groups last and in order, so
every query keeps its causal position (`4 * k + pos % 4`) and the sinks,
softmax and RoPE (applied before caching) are unchanged.

Per request, the vector subcores (`max(workers // R, 1)` a request) scan the
union's bits into a group list, then copy it in chunks of `lanes` groups:
one indexed gather from the caches' group views (32-bit, as the indexed
transfers needed on a v6e, observed) and one contiguous write. Past the
union, up to the end of its KV block, a valid dummy group fills the pages, so
no NaN byte pattern meets a zero probability in `P @ V`. Each query's
selection over the compact groups becomes its new mask words.

On a v6e, the SparseCore calls take ~20 us plus ~5.2 ns a group they copy
(~1 TB/s of reads and writes) and save the verify call ~0.85 us a (request,
KV block) it skips: from 8 windows over 32k tokens with ~1,000 groups each,
418 us of verify call become ~120 us, in two stages whose copies and
attention overlap. `attend_compacted` decides per step
from the union sizes and runs either the SparseCore call and the verify call
over its pages, or the verify call over the caches.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper

GROUP = 4
# Groups a selection holds at most: the IndexPool budget plus the own group.
SELECTION_GROUPS = 512
# Compact KV tokens a stage may use (41 MiB of 1,024-token pages); a step
# that needs more reads the caches.
STAGE_TOKENS = 64 * 1024
# Ints per window in `meta`.
_META = 8
# A prefill block's `meta` (`_block_plan`): t0, page0, n_ctx, this rank's
# groups before the block's first own group, n, slot, rows, own groups, then
# the own groups (local index, -1 on another rank), padded to 8 ints.
_BLOCK_HEAD = 8


def own_max(bq: int) -> int:
    """Own groups a block of `bq` rows spans at most (`bq` positions from
    the last of a group)."""
    return (bq + 2) // GROUP + 1


def block_meta_size(bq: int) -> int:
    return _BLOCK_HEAD + -(-own_max(bq) // 8) * 8


# Groups an indexed gather copies, and gathers buffered and in flight.
_CHUNK = 16
_NBUF, _AHEAD = 4, 2
# The step's cost model, fitted to steps measured on a v6e, in the verify
# call's (request, KV block) steps of ~0.85 us: the compacted verify takes
# the fixed blocks, more a window, and its copies (5.2 ns a group, 0.8 blocks
# a compact block of 128 groups) and compact blocks, serially in one run; in
# two, a second run's fixed blocks more, but the second run's copies overlap
# the first's verify call.
_FIXED_BLOCKS = 18
_WINDOW_BLOCKS = 1.4
_COPY_BLOCKS = 0.8
_RUN_BLOCKS = 15
# Planning (the union sizes) takes ~7 us of small TensorCore ops on a v6e: a
# step that can't save that much even with the smallest unions skips it.
_PLAN_BLOCKS = 8


class CompactKV(NamedTuple):
    """A verify call's caches and metadata over compact pages
    (`mla.hy4_flash_mla`'s `compact_verify`)."""

    cache_nope: jax.Array  # [pages, page, 4, 128] u8
    cache_rope: jax.Array  # [pages, page // 4, 4, 128] u8
    words: jax.Array  # [T, 1, Wc] int32
    seq_lens: jax.Array  # [S] int32
    block_tables: jax.Array  # [S * pages_per_seq] int32


def _kernel(
    head_hbm,  # [_META] int32: this stage's first and end window
    meta_hbm,  # [R * _META] int32 ([R * _META_BLOCK] with `prefill`)
    words_hbm,  # [T, 1, W] int32
    tables_hbm,  # [S * pps] int32 (pps a lane multiple)
    nope_hbm,  # [P, page, 4, 128] u8
    rope_hbm,  # [P, page // 4, 4, 128] u8
    nope_out,  # [Pc * gpp, 4, 4, 128] u8
    rope_out,  # [Pc * gpp, 4, 128] u8
    words_out,  # [T, 1, Wc] int32
    head_v,  # [_META]
    meta_v,  # [_META]
    words_v,  # [Q * W]: the window's selections
    table_v,  # [pps]
    groups_v,  # [cap + 2 * lanes]: the compact groups' cache groups
    out_v,  # [Q * lanes]: one block of compact words
    index_v,  # [_NBUF, _CHUNK]
    nope_v,  # [_NBUF, _CHUNK, 4, 1, 128] int32
    rope_v,  # [_NBUF, _CHUNK, 1, 128] int32
    gather_sems,  # DMA [_NBUF]
    write_sems,  # DMA [_NBUF]
    load_sem,  # DMA
    *,
    q_len: int,
    lanes: int,
    workers: int,
    num_cores: int,
    page: int,
    bkv: int,
    prefill: bool = False,
    block_workers: int = 1,
):
    """Verify windows, or with `prefill` blocks of prefill rows over this
    rank's share of a split cache (`_block_plan`): a block's rows past its
    end join no union and keep their words, and its own groups come from
    `meta` (-1 for a group on another rank: the dummy, never selected);
    at least `block_workers` subcores share a block's copies."""
    width = words_v.shape[0] // q_len
    size = block_meta_size(q_len) if prefill else _META
    owns = own_max(q_len) if prefill else 3
    pps = table_v.shape[0]
    gpp = page // GROUP
    # The caches by group, then (4, 128) u8 tiles as 128 words: on a v6e the
    # indexed transfers needed 32-bit values (observed).
    nope_hbm = nope_hbm.reshape(-1, GROUP, 4, 128).bitcast(jnp.int32)
    rope_hbm = rope_hbm.reshape(-1, 4, 128).bitcast(jnp.int32)
    nope_out, rope_out = nope_out.bitcast(jnp.int32), rope_out.bitcast(jnp.int32)
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)

    def scalar(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    pltpu.sync_copy(head_hbm, head_v)
    lo, num_req = scalar(head_v, 0), scalar(head_v, 1) - scalar(head_v, 0)
    per = jnp.maximum(workers // jnp.maximum(num_req, 1), block_workers)
    part = wid % per
    stride = workers // per

    @pl.loop(0, (num_req - wid // per + stride - 1) // stride)
    def _(it):
        r = lo + wid // per + it * stride
        at = pl.multiple_of(r * size, size)
        pltpu.sync_copy(meta_hbm.at[pl.ds(at, size)], meta_v)
        t0, page0 = scalar(meta_v, 0), scalar(meta_v, 1)
        n_ctx, g0 = scalar(meta_v, 2), scalar(meta_v, 3)
        n, slot = scalar(meta_v, 4), scalar(meta_v, 5)
        rows = scalar(meta_v, 6) if prefill else q_len
        last = words_hbm.shape[0] - 1
        loads = [
            pltpu.make_async_copy(
                words_hbm.at[jnp.minimum(t0 + q, last) if prefill else t0 + q, 0],
                words_v.at[pl.ds(q * width, width)],
                load_sem,
            )
            for q in range(q_len)
        ]
        loads.append(
            pltpu.make_async_copy(
                tables_hbm.at[pl.ds(pl.multiple_of(slot * pps, lanes), pps)],
                table_v,
                load_sem,
            )
        )
        for d in loads:
            d.start()
        for d in loads:
            d.wait()

        # The union's groups before the window (`< g0`), set bits only.
        def scan(v, count):
            u = words_v[pl.ds(pl.multiple_of(v * lanes, lanes), lanes)]
            for q in range(1, q_len):
                w = words_v[pl.ds(pl.multiple_of(q * width + v * lanes, lanes), lanes)]
                if prefill:
                    w = jnp.where(q < rows, w, 0)
                u = u | w
            word = v * lanes + lane
            full = jnp.where(word < g0 // 32, -1, (1 << (g0 % 32)) - 1)
            u = u & jnp.where(word <= g0 // 32, full, 0).astype(jnp.int32)

            def take(carry):
                u, count = carry
                low = u & (-u)
                bit = lax.bitcast_convert_type(low.astype(jnp.float32), jnp.int32)
                bit = ((bit >> 23) & 255) - 127
                live = u != 0
                plsc.store_compressed(
                    groups_v.at[pl.ds(count, lanes)], word * 32 + bit, mask=live
                )
                return u ^ low, count + jnp.sum(live.astype(jnp.int32))

            def more(carry):
                return jnp.sum(jnp.where(carry[0] != 0, 1, 0)) > 0

            return lax.while_loop(more, take, (u, count))[1]

        lax.fori_loop(0, (g0 + 32 * lanes - 1) // (32 * lanes), scan, jnp.int32(0))
        # Then the window's own groups, in order: at most `owns`, within the
        # vectors from the aligned base of n_ctx.
        base = pl.multiple_of(n_ctx - (n_ctx & (lanes - 1)), lanes)
        for c in range(-(-(lanes - 1 + owns) // lanes)):
            at = pl.ds(base + c * lanes, lanes)
            k = base + c * lanes + lane
            own = (k >= n_ctx) & (k < n)
            if prefill:
                at_own = _BLOCK_HEAD + jnp.clip(k - n_ctx, 0, owns - 1)
                listed = plsc.load_gather(meta_v, [at_own])
                groups_v[at] = jnp.where(own, listed, groups_v[at])
            else:
                groups_v[at] = jnp.where(own, g0 + k - n_ctx, groups_v[at])

        # Chunks of `_CHUNK` compact groups up to the end of the union's KV
        # block, this worker's every `per`-th; past the union, the dummy.
        chunks = (n * GROUP + bkv - 1) // bkv * (bkv // GROUP) // _CHUNK
        mine = jnp.maximum(chunks - part + per - 1, 0) // per
        dummy = scalar(table_v, 0) * gpp

        def gathers(i):
            b = i % _NBUF
            return [
                pltpu.make_async_copy(
                    src.at[index_v.at[b]], buf.at[b], gather_sems.at[b]
                )
                for src, buf in ((nope_hbm, nope_v), (rope_hbm, rope_v))
            ]

        def writes(i):
            b = i % _NBUF
            out = pl.ds(page0 * gpp + (part + i * per) * _CHUNK, _CHUNK)
            return [
                pltpu.make_async_copy(buf.at[b], dst.at[out], write_sems.at[b])
                for buf, dst in ((nope_v, nope_out), (rope_v, rope_out))
            ]

        def issue(i):
            c, b = part + i * per, i % _NBUF
            for m in range(_CHUNK // lanes):
                k0 = pl.multiple_of(c * _CHUNK + m * lanes, lanes)
                g = groups_v[pl.ds(k0, lanes)]
                pg = plsc.load_gather(table_v, [jnp.clip(g // gpp, 0, pps - 1)])
                keep = k0 + lane < n
                if prefill:  # the dummy for an own group on another rank
                    keep = keep & (g >= 0)
                index_v[b, pl.ds(m * lanes, lanes)] = jnp.where(
                    keep, pg * gpp + g % gpp, dummy
                )
            for d in gathers(i):
                d.start()

        for j in range(_AHEAD):

            @pl.when(j < mine)
            def _(j=j):
                issue(j)

        @pl.loop(0, mine)
        def _(i):
            @pl.when(i + _AHEAD < mine)
            def _():
                @pl.when(i + _AHEAD >= _NBUF)
                def _():
                    for d in writes(i + _AHEAD - _NBUF):
                        d.wait()

                issue(i + _AHEAD)

            for d in gathers(i):
                d.wait()
            for d in writes(i):
                d.start()

        @pl.loop(jnp.maximum(mine - _NBUF, 0), mine)
        def _(i):
            for d in writes(i):
                d.wait()

        # Each query's selection over the compact groups, one block of
        # `lanes` words (32 * lanes groups) at a time, the blocks shared out.
        @pl.loop(0, (n + 32 * lanes - 1) // (32 * lanes))
        def _(jb):
            @pl.when(jb % per == part)
            def _():
                for q in range(q_len):
                    block = jnp.zeros((lanes,), jnp.int32)
                    for jj in range(lanes):
                        word = jnp.int32(0)
                        for c in range(32 // lanes):
                            k0 = (jb * lanes + jj) * 32 + c * lanes
                            k = k0 + lane
                            g = groups_v[pl.ds(pl.multiple_of(k0, lanes), lanes)]
                            sel = plsc.load_gather(
                                words_v, [q * width + jnp.clip(g >> 5, 0, width - 1)]
                            )
                            bit = (sel >> (g & 31)) & 1
                            keep = (k < n) & (g >= 0) if prefill else k < n
                            hit = bit & keep.astype(jnp.int32)
                            word = word + jnp.sum(hit << (k & 31))
                        block = jnp.where(lane == jj, word, block)
                    out_v[pl.ds(q * lanes, lanes)] = block
                for q in range(q_len):

                    def write(q=q):
                        pltpu.sync_copy(
                            out_v.at[pl.ds(q * lanes, lanes)],
                            words_out.at[
                                t0 + q,
                                0,
                                pl.ds(pl.multiple_of(jb * lanes, lanes), lanes),
                            ],
                        )

                    if not prefill:
                        write()
                if prefill:  # the rows' words in flight together
                    outs = [
                        pltpu.make_async_copy(
                            out_v.at[pl.ds(q * lanes, lanes)],
                            words_out.at[
                                t0 + q,
                                0,
                                pl.ds(pl.multiple_of(jb * lanes, lanes), lanes),
                            ],
                            load_sem,
                        )
                        for q in range(q_len)
                    ]
                    for q, d in enumerate(outs):
                        pl.when(q < rows)(d.start)
                    for q, d in enumerate(outs):
                        pl.when(q < rows)(d.wait)


def _cost(compact_blocks, windows, stages):
    """The compacted verify's blocks over `compact_blocks` of `windows`
    (the cost model above), and whether two runs take fewer than one."""
    c = compact_blocks.astype(jnp.float32)
    copy = _COPY_BLOCKS * c
    one = _FIXED_BLOCKS + _WINDOW_BLOCKS * windows.astype(jnp.float32) + copy + c
    if stages == 1:
        return one, jnp.bool_(False)
    two = one + _RUN_BLOCKS + (jnp.maximum(copy, c) - copy - c) / 2
    return jnp.minimum(one, two), two < one


class _Plan(NamedTuple):
    use: jax.Array  # bool: compaction pays this step
    bounds: jax.Array  # [stages + 1] int32: each stage's first window
    meta: jax.Array  # [R * _META] int32, the kernel's
    seq_lens: jax.Array  # [S] compact KV lengths
    block_tables: jax.Array  # [S * pages_per_seq] its stage's compact pages


def _windows(seq_lens, distribution, *, tokens, q_len):
    """Each possible verify window's index, whether it is one, and its KV
    length: the runner leads the verify segment, from `distribution[0]`,
    with full windows (`static_verify_q_len`), at most `tokens // q_len`."""
    windows = min(seq_lens.shape[0], tokens // q_len)
    r = jnp.arange(windows, dtype=jnp.int32)
    live = r < distribution[1] - distribution[0]
    seq = lax.dynamic_slice(
        jnp.pad(seq_lens, (0, windows)), (distribution[0],), (windows,)
    )
    return r, live, jnp.where(live, seq, q_len)


def _plan(
    words,
    seq_lens,
    query_start_loc,
    distribution,
    *,
    q_len,
    bkv,
    page,
    stage_pages,
    stages,
):
    """Each verify window's union size, stage, compact pages and length, and
    whether the compaction pays (the cost model above)."""
    tokens, _, width = words.shape
    slots = seq_lens.shape[0]
    pages_per_seq = -(-q_len * SELECTION_GROUPS * GROUP // page)
    first = distribution[0]
    num_req = distribution[1] - first
    r, live, seq = _windows(seq_lens, distribution, tokens=tokens, q_len=q_len)
    windows = r.shape[0]
    t0 = query_start_loc[first] + r * q_len
    g0 = (seq - q_len) // GROUP
    # The union of each window's selections before its own groups.
    rows = jnp.clip(t0[:, None] + jnp.arange(q_len)[None, :], 0, tokens - 1)
    union = jnp.bitwise_or.reduce(words[rows, 0, :], axis=1)  # [R, W]
    word = jnp.arange(width, dtype=jnp.int32)[None, :]
    edge = (jnp.left_shift(1, g0 % 32) - 1)[:, None]
    before = jnp.where(
        word < (g0 // 32)[:, None], -1, jnp.where(word == (g0 // 32)[:, None], edge, 0)
    )
    n_ctx = jnp.sum(lax.population_count(union & before.astype(jnp.int32)), axis=1)
    n = jnp.where(live, n_ctx + (seq - 1) // GROUP - g0 + 1, 0)
    blocks = (n * GROUP + bkv - 1) // bkv
    need = (blocks * bkv + page - 1) // page
    # Windows in `stages` runs of `per`, each run's pages from 0.
    cost, split = _cost(jnp.sum(blocks), num_req, stages)
    full = jnp.sum(jnp.where(live, (seq + bkv - 1) // bkv, 0))
    # The windows in one run or two of `per`, each run's pages from 0.
    per = jnp.maximum(jnp.where(split, (num_req + 1) // 2, num_req), 1)
    page0 = jnp.cumsum(need) - need
    page0 = page0 - lax.cummax(jnp.where(r % per == 0, page0, 0))
    use = (full > cost) & (jnp.max(page0 + need) <= stage_pages)
    meta = jnp.stack([t0, page0, n_ctx, g0, n, first + r, seq, seq], axis=1)
    bounds = jnp.minimum(jnp.arange(stages + 1, dtype=jnp.int32) * per, num_req)
    seq_c = jnp.where(live, GROUP * (n - 1) + (seq - 1) % GROUP + 1, 0)
    table = page0[:, None] + jnp.arange(pages_per_seq, dtype=jnp.int32)[None, :]
    table = jnp.where(live[:, None], jnp.minimum(table, stage_pages - 1), 0)
    # By slot: the windows' rows from `first`, zero elsewhere.
    seq_c = lax.dynamic_update_slice(
        jnp.zeros(slots + windows, jnp.int32), seq_c, (first,)
    )
    table = lax.dynamic_update_slice(
        jnp.zeros((slots + windows, pages_per_seq), jnp.int32), table, (first, 0)
    )
    return _Plan(
        use,
        bounds,
        meta.astype(jnp.int32).reshape(-1),
        seq_c[:slots],
        table[:slots].reshape(-1),
    )


def _copy(
    plan,
    stage,
    words,
    block_tables,
    cache_nope,
    cache_rope,
    *,
    q_len,
    bkv,
    stage_pages,
    sc_info,
):
    """One SparseCore call: `plan`'s compact pages and words for one stage."""
    tokens, _, width = words.shape
    slots = plan.seq_lens.shape[0]
    pps = block_tables.shape[0] // slots
    page = cache_nope.shape[1]
    lanes = sc_info.num_lanes
    cap = q_len * SELECTION_GROUPS
    gpp = page // GROUP
    pps_lanes = -(-pps // lanes) * lanes
    tables = jnp.pad(block_tables.reshape(slots, pps), ((0, 0), (0, pps_lanes - pps)))
    head = jnp.zeros(_META, jnp.int32).at[:2].set(plan.bounds[stage : stage + 2])
    nope, rope, compact_words = core_map_helper.kernel(
        functools.partial(
            _kernel,
            q_len=q_len,
            lanes=lanes,
            workers=sc_info.num_cores * sc_info.num_subcores,
            num_cores=sc_info.num_cores,
            page=page,
            bkv=bkv,
        ),
        out_type=(
            jax.ShapeDtypeStruct((stage_pages * gpp, GROUP, 4, 128), cache_nope.dtype),
            jax.ShapeDtypeStruct((stage_pages * gpp, 4, 128), cache_rope.dtype),
            jax.ShapeDtypeStruct((tokens, 1, -(-cap // 32 // 128) * 128), jnp.int32),
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        scratch_types=[
            pltpu.VMEM((_META,), jnp.int32),
            pltpu.VMEM((_META,), jnp.int32),
            pltpu.VMEM((q_len * width,), jnp.int32),
            pltpu.VMEM((pps_lanes,), jnp.int32),
            pltpu.VMEM((cap + 2 * lanes,), jnp.int32),
            pltpu.VMEM((q_len * lanes,), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK, GROUP, 1, 128), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK, 1, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="hy4_flash_dsa_compact_sc",
    )(
        pltpu.with_memory_space_constraint(head, pltpu.HBM),
        pltpu.with_memory_space_constraint(plan.meta, pltpu.HBM),
        pltpu.with_memory_space_constraint(words, pltpu.HBM),
        pltpu.with_memory_space_constraint(tables.reshape(-1), pltpu.HBM),
        pltpu.with_memory_space_constraint(cache_nope, pltpu.HBM),
        pltpu.with_memory_space_constraint(cache_rope, pltpu.HBM),
    )
    # In HBM, where the verify call streams them. Without the tag XLA may
    # stage the pages through VMEM between the calls, as xprof traces on a
    # v6e showed for the IndexPool caches (`indexpool.update_pool`).
    return CompactKV(
        pltpu.with_memory_space_constraint(
            nope.reshape(stage_pages, page, 4, 128), pltpu.HBM
        ),
        pltpu.with_memory_space_constraint(
            rope.reshape(stage_pages, gpp, 4, 128), pltpu.HBM
        ),
        compact_words,
        plan.seq_lens,
        plan.block_tables,
    )


def _check(words, cache_nope, bkv, sc_info):
    page = cache_nope.shape[1]
    lanes = sc_info.num_lanes
    assert page % bkv == 0 and bkv % (GROUP * lanes) == 0, (page, bkv)
    assert words.shape[2] % lanes == 0 and words.dtype == jnp.int32, words.shape


class BlockPlan(NamedTuple):
    """Prefill blocks over this rank's selected groups (`compact_prefill_blocks`)."""

    use: jax.Array  # bool: the compact pages fit this step
    meta: jax.Array  # [G * block_meta_size(bq)] int32, the kernel's
    count: jax.Array  # [] int32 blocks
    seq_lens: jax.Array  # [G] compact lengths
    block_tables: jax.Array  # [G * pps] compact pages
    query_start_loc: jax.Array  # [G + 1] each block's first row


def _local_group(g, rank, shards):
    """Global group `g`'s index among this rank's groups (`mla.shard_words`:
    local word `k` is word `k * shards + rank`), -1 on another rank."""
    word = g // 32
    return jnp.where(word % shards == rank, word // shards * 32 + g % 32, -1)


def _local_groups_before(g, rank, shards):
    """How many of this rank's groups come before global group `g`."""
    word = g // 32
    full = jnp.maximum(word - rank + shards - 1, 0) // shards
    return 32 * full + jnp.where(word % shards == rank, g % 32, 0)


def block_pages(bq: int, bkv: int, page: int) -> int:
    """Compact pages a block of `bq` rows may need."""
    tokens = (bq * SELECTION_GROUPS + own_max(bq)) * GROUP
    return -(-tokens // bkv) * bkv // page


def _block_plan(
    words,
    seq_lens,
    query_start_loc,
    first,
    end,
    rank,
    *,
    shards,
    bq,
    bkv,
    page,
    stage_pages,
):
    """Requests `first..end`'s rows in blocks of `bq` from each request's
    first row (as `mla.page_lists`), each block's union of this rank's
    selections before its own groups, then its own groups (the dummy for
    one on another rank), as a request over compact pages whose last `rows`
    positions are the block's queries."""
    tokens, _, width = words.shape
    num_seqs = seq_lens.shape[0]
    blocks = -(-tokens // bq) + num_seqs
    seqs = jnp.arange(num_seqs, dtype=jnp.int32)
    in_call = (seqs >= first) & (seqs < end)
    q_lens = query_start_loc[1:] - query_start_loc[:-1]
    per_seq = jnp.where(in_call, (q_lens + bq - 1) // bq, 0)
    ends = jnp.cumsum(per_seq)
    count = ends[-1]
    b = jnp.arange(blocks, dtype=jnp.int32)
    live = b < count
    seq = jnp.searchsorted(ends, b, side="right").astype(jnp.int32)
    seq = jnp.clip(seq, 0, num_seqs - 1)
    t0 = query_start_loc[seq] + (b - (ends[seq] - per_seq[seq])) * bq
    rows = jnp.where(live, jnp.minimum(bq, query_start_loc[seq + 1] - t0), 0)
    p0 = seq_lens[seq] - (query_start_loc[seq + 1] - t0)
    p_last = p0 + jnp.maximum(rows, 1) - 1
    g0 = p0 // GROUP
    own = jnp.where(live, p_last // GROUP - g0 + 1, 0)
    r = jnp.arange(bq, dtype=jnp.int32)
    at = jnp.clip(t0[:, None] + r[None, :], 0, tokens - 1)
    sel = jnp.where((r[None, :] < rows[:, None])[:, :, None], words[at, 0, :], 0)
    union = jnp.bitwise_or.reduce(sel, axis=1)  # [G, W]
    lg0 = _local_groups_before(g0, rank, shards)
    word = jnp.arange(width, dtype=jnp.int32)[None, :]
    edge = (jnp.left_shift(1, lg0 % 32) - 1)[:, None]
    before = jnp.where(
        word < (lg0 // 32)[:, None],
        -1,
        jnp.where(word == (lg0 // 32)[:, None], edge, 0),
    )
    n_ctx = jnp.sum(lax.population_count(union & before.astype(jnp.int32)), axis=1)
    n_ctx = jnp.where(live, n_ctx, 0)
    n = n_ctx + own
    j = jnp.arange(block_meta_size(bq) - _BLOCK_HEAD, dtype=jnp.int32)[None, :]
    owns = jnp.where(j < own[:, None], _local_group(g0[:, None] + j, rank, shards), -1)
    need = (n * GROUP + bkv - 1) // bkv * (bkv // page)
    page0 = jnp.cumsum(need) - need
    use = jnp.sum(need) <= stage_pages
    seq_c = jnp.where(live, GROUP * (n - 1) + p_last % GROUP + 1, 0)
    pps = block_pages(bq, bkv, page)
    table = page0[:, None] + jnp.arange(pps, dtype=jnp.int32)[None, :]
    table = jnp.where(live[:, None], jnp.minimum(table, stage_pages - 1), 0)
    head = jnp.stack([t0, page0, n_ctx, lg0, n, seq, rows, own], axis=1)
    meta = jnp.concatenate([head, owns], axis=1).astype(jnp.int32)
    last = query_start_loc[end]
    cu = jnp.concatenate([jnp.where(live, t0, last), last[None]]).astype(jnp.int32)
    return BlockPlan(
        use, meta.reshape(-1), count, seq_c.astype(jnp.int32), table.reshape(-1), cu
    )


def compact_prefill_blocks(
    words: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    first,
    end,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    rank: jax.Array,
    *,
    shards: int,
    bq: int,
    bkv: int,
    stage_pages: int,
    sc_info,
    block_workers: int = 1,
) -> tuple[CompactKV, BlockPlan]:
    """Each block of `bq` prefill rows' selected groups among this rank's
    share of a split cache (`mla.write_kv_sharded`), in compact pages.

    A block's rows select their groups from the whole context, so a block
    that streams every page it touches reads most of them; its union is a
    small fraction. Each block becomes a request over its own compact pages
    (`BlockPlan`): the union of its rows' selections before its first own
    group, in order, then its own groups (a valid dummy for one on another
    rank, which no row selects), so each row keeps its causal place among
    them and the masked latent attention over the compact pages
    (`mla._sharded_call` with one shard) gives the same output and
    log-sum-exp.

    Args:
        words: `[T, 1, W]` int32 this rank's words (`mla.shard_words`).
        seq_lens, block_tables, query_start_loc: the MLA metadata; the
            tables are this rank's pages of `TOKENS_PER_WORD` tokens.
        first, end: The prefill requests.
        cache_nope, cache_rope: this rank's caches, after this step's writes.
        rank: `[]` int32 rank.
        shards: Ranks sharing the caches.
        bq: Rows a block.
        bkv: The attention call's KV block: each block's pages fill to it.
        stage_pages: Compact pages to allocate; a step needing more doesn't
            use them (`BlockPlan.use`).
        sc_info: `plsc.get_sparse_core_info()`.
        block_workers: Vector subcores at least that share a block's copies.
    """
    page = cache_nope.shape[1]
    lanes = sc_info.num_lanes
    assert bkv % page == 0 and bkv % (GROUP * _CHUNK) == 0, (page, bkv)
    assert words.shape[2] % lanes == 0 and words.dtype == jnp.int32, words.shape
    plan = _block_plan(
        words,
        seq_lens,
        query_start_loc,
        first,
        end,
        rank,
        shards=shards,
        bq=bq,
        bkv=bkv,
        page=page,
        stage_pages=stage_pages,
    )
    tokens, _, width = words.shape
    slots = seq_lens.shape[0]
    pps = block_tables.shape[0] // slots
    cap = bq * SELECTION_GROUPS + own_max(bq)
    gpp = page // GROUP
    pps_lanes = -(-pps // lanes) * lanes
    tables = jnp.pad(block_tables.reshape(slots, pps), ((0, 0), (0, pps_lanes - pps)))
    # The copies run before the caller picks the compact pages or the
    # caches, so a plan that doesn't fit copies no block: its pages would
    # land past the stage.
    head = jnp.zeros(_META, jnp.int32).at[1].set(jnp.where(plan.use, plan.count, 0))
    size = block_meta_size(bq)
    nope, rope, compact_words = core_map_helper.kernel(
        functools.partial(
            _kernel,
            q_len=bq,
            lanes=lanes,
            workers=sc_info.num_cores * sc_info.num_subcores,
            num_cores=sc_info.num_cores,
            page=page,
            bkv=bkv,
            prefill=True,
            block_workers=block_workers,
        ),
        out_type=(
            jax.ShapeDtypeStruct((stage_pages * gpp, GROUP, 4, 128), cache_nope.dtype),
            jax.ShapeDtypeStruct((stage_pages * gpp, 4, 128), cache_rope.dtype),
            jax.ShapeDtypeStruct((tokens, 1, -(-cap // 32 // 128) * 128), jnp.int32),
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        scratch_types=[
            pltpu.VMEM((_META,), jnp.int32),
            pltpu.VMEM((size,), jnp.int32),
            pltpu.VMEM((bq * width,), jnp.int32),
            pltpu.VMEM((pps_lanes,), jnp.int32),
            pltpu.VMEM((cap + bkv // GROUP + 4 * lanes,), jnp.int32),
            pltpu.VMEM((bq * lanes,), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK, GROUP, 1, 128), jnp.int32),
            pltpu.VMEM((_NBUF, _CHUNK, 1, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.SemaphoreType.DMA,
        ],
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="hy4_flash_dsa_compact_prefill_sc",
    )(
        pltpu.with_memory_space_constraint(head, pltpu.HBM),
        pltpu.with_memory_space_constraint(plan.meta, pltpu.HBM),
        pltpu.with_memory_space_constraint(words, pltpu.HBM),
        pltpu.with_memory_space_constraint(tables.reshape(-1), pltpu.HBM),
        pltpu.with_memory_space_constraint(cache_nope, pltpu.HBM),
        pltpu.with_memory_space_constraint(cache_rope, pltpu.HBM),
    )
    kv = CompactKV(
        pltpu.with_memory_space_constraint(
            nope.reshape(stage_pages, page, 4, 128), pltpu.HBM
        ),
        pltpu.with_memory_space_constraint(
            rope.reshape(stage_pages, gpp, 4, 128), pltpu.HBM
        ),
        compact_words,
        plan.seq_lens,
        plan.block_tables,
    )
    return kv, plan


def attend_compacted(
    attend: Callable[..., jax.Array],
    out: jax.Array,
    words: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    *,
    verify_q_len: int,
    bkv: int,
    stage_pages: int,
    stages: int,
    sc_info,
) -> jax.Array:
    """The verify windows' attention, `attend(out, kv, segment)` per stage
    over their selected groups in compact pages on the steps where that
    pays, else `attend(out)` over the caches.

    With `stages` 2, a step with enough groups splits its windows into two
    runs. In xprof traces on a v6e, the second run's SparseCore call copies
    its groups while the TensorCore attends the first run's (with
    `--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment`). A step
    that would not pay even with the smallest unions, each window's first
    selection and its own groups, skips the union sizes and the SparseCore
    calls entirely.
    """
    assert stages in (1, 2), stages
    _check(words, cache_nope, bkv, sc_info)
    kw = dict(q_len=verify_q_len, bkv=bkv, stage_pages=stage_pages)
    _, live, seq = _windows(
        seq_lens, distribution, tokens=words.shape[0], q_len=verify_q_len
    )
    g0 = (seq - verify_q_len) // GROUP
    least = jnp.minimum(g0, SELECTION_GROUPS - 1) + (seq - 1) // GROUP - g0 + 1
    full = jnp.sum(jnp.where(live, (seq + bkv - 1) // bkv, 0))
    fewest = jnp.sum(jnp.where(live, (least * GROUP + bkv - 1) // bkv, 0))

    def planned(out):
        plan = _plan(
            words,
            seq_lens,
            query_start_loc,
            distribution,
            page=cache_nope.shape[1],
            stages=stages,
            **kw,
        )

        def compacted(out):
            for stage in range(stages):
                kv = _copy(
                    plan,
                    stage,
                    words,
                    block_tables,
                    cache_nope,
                    cache_rope,
                    sc_info=sc_info,
                    **kw,
                )
                segment = distribution[0] + plan.bounds[stage : stage + 2]
                out = attend(out, kv, segment)
            return out

        return lax.cond(plan.use, compacted, attend, out)

    least_cost, _ = _cost(fewest, distribution[1] - distribution[0], stages)
    return lax.cond(full > least_cost + _PLAN_BLOCKS, planned, attend, out)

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
"""Hy4-Flash IndexPool group selection on the SparseCores' vector subcores.

The TensorCore selection (`indexpool._select_words`) finds each row's
`budget`-th largest score by 49 counting passes over the row: 32 for its
bits, 16 for the lowest groups among ties. A vector subcore builds a
histogram instead: one pass per key byte, scattering each key's byte into
256 buckets (`plsc.addupdate_scatter`), and the bucket holding the k-th key
gives that byte. It stops as soon as every key sharing the found prefix is
kept, usually after 3 of the 4 bytes. All 32 subcores of a v6e select a row
of 2,048 / 4,096 / 8,192 visible groups in 0.18 / 0.31 / 0.55 us on
average, about 1.3 times the TensorCore's time for its passes, so the
selection is worth moving only while the TensorCore does other work:
`indexpool.select_groups` hands the SparseCores the rows of the prefill
blocks it scores first and selects the other blocks itself meanwhile.

The rows come as a per-token table: token `t` is a row when its visible
group count `meta[META_HEAD + t]` is non-negative, and the rows lie between
the tokens `meta[0]` and `meta[1]`. Subcore `w` (the cores interleaved) takes
tokens `meta[0] + w, meta[0] + w + workers, ...`, fetching the next row's
keys during the current one; the rows the TensorCore leaves are consecutive
blocks, so the subcores get about as many each. The kernel is kept small.
Measured on a v6e, its code was loaded at each call, and an unrolled kernel
spent more on the load than it gained.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper

_INT_MIN = np.int32(-(2**31))
_BUCKETS = 256
# The `meta` entries before the tokens' visible group counts, filling one
# vector of the smallest SparseCore: the first and the end token holding
# rows, then unused.
META_HEAD = 8
# The 32-bit words (4 MiB) that the subcores of a v6e SparseCore may take
# together from its shared SPMEM, which holds every subcore's scratch.
# `pltpu.SparseCoreInfo` has no SPMEM size, so the bound comes from a compile
# on a v6e: the rows of a 131,072-token context asked for 1,056,768 words and
# failed to compile (E3000).
SPMEM_WORDS = 1 << 20


def fits(gk: int, width: int, tokens: int, sc_info, buffers: int = 2) -> bool:
    """Whether `select_words`'s scratch for rows of `gk` keys (`buffers` rows
    of them), `width` words and `tokens` tokens fits in the SparseCore's
    shared SPMEM, once per subcore (every subcore's, whatever the mesh)."""
    words = buffers * gk + 2 * _BUCKETS + width + META_HEAD + tokens
    return sc_info.num_subcores * words < SPMEM_WORDS


def _select_kernel(
    keys_hbm,  # [T + pad, 1, Gk] f32 bits of int32 sort keys
    meta_hbm,  # [META_HEAD + T] int32
    out_hbm,  # [T, 1, W] int32
    keys_v,  # [2 * Gk] f32: two rows' keys, or [Gk]: one row's
    hist,  # [_BUCKETS]
    suffix,  # [_BUCKETS]: count(digit >= b)
    words,  # [W]
    meta_v,  # [META_HEAD + T]
    sems,  # DMA [2]
    *,
    budget: int,
    lanes: int,
    workers: int,
    num_cores: int,
):
    _, _, gk = keys_hbm.shape
    width = words.shape[0]
    block = 32 * lanes  # groups per vector of words
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)
    pltpu.sync_copy(meta_hbm, meta_v)

    def scalar_at(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    def upper_of(r):
        return scalar_at(meta_v, META_HEAD + r)

    def key_blocks(r):
        """Blocks of keys row `r` reads: those of the groups it sees, if it
        is a row and selects."""
        u = upper_of(r)
        return jnp.where(u > budget, (jnp.minimum(u, gk) + block - 1) // block, 0)

    def fetch(r, slot, wait):
        @pl.loop(0, key_blocks(r))
        def _(j):
            copy = pltpu.make_async_copy(
                keys_hbm.at[r, 0, pl.ds(pl.multiple_of(j * block, block), block)],
                keys_v.at[pl.ds(pl.multiple_of(slot * gk + j * block, block), block)],
                sems.at[slot],
            )
            if wait:
                copy.wait()
            else:
                copy.start()

    def row(r, slot):
        u = upper_of(r)
        over = u > budget
        nblk = key_blocks(r)
        nv = (u + lanes - 1) // lanes

        def at(i):
            return pl.ds(pl.multiple_of(slot * gk + i * lanes, lanes), lanes)

        def load(i):
            return lax.bitcast_convert_type(keys_v[at(i)], jnp.int32)

        def store(i, key):
            keys_v[at(i)] = lax.bitcast_convert_type(key, jnp.float32)

        def find(need):
            """The largest digit b with count(digit >= b) >= need, the
            count above it and the count at it."""

            def body(j, carry):
                above, n_short = carry
                v = pl.multiple_of((_BUCKETS // lanes - 1 - j) * lanes, lanes)
                h = hist[pl.ds(v, lanes)]
                s = above + jnp.sum(h) - plsc.cumsum(h) + h
                suffix[pl.ds(v, lanes)] = s
                return jnp.max(s), n_short + jnp.sum(jnp.where(s < need, 1, 0))

            zero = jnp.int32(0)
            _, n_short = lax.fori_loop(
                0, _BUCKETS // lanes, body, (zero, zero), unroll=2
            )
            b = _BUCKETS - 1 - n_short
            at_b = scalar_at(suffix, b)
            above = jnp.where(
                b < _BUCKETS - 1, scalar_at(suffix, jnp.minimum(b + 1, _BUCKETS - 1)), 0
            )
            return b, above, at_b - above

        def digit_pass(carry):
            """Histogram key byte `d` (most significant first) of the keys
            with the prefix found so far."""
            d, prefix, need, _ = carry
            shift = 24 - 8 * d

            @plsc.parallel_loop(0, _BUCKETS // lanes, unroll=4)
            def _(i):
                hist[pl.ds(i * lanes, lanes)] = jnp.zeros((lanes,), jnp.int32)

            # The top byte holds the sign: flipping its high bit orders its
            # digits as the keys.
            flip = jnp.where(d == 0, 128, 0)

            @plsc.parallel_loop(0, nv, unroll=4)
            def _(i):
                s = load(i)
                ok = jnp.logical_or(d == 0, (s >> (shift + 8)) == prefix)
                plsc.addupdate_scatter(
                    hist,
                    [((s >> shift) & 255) ^ flip],
                    jnp.ones((lanes,), jnp.int32),
                    mask=jnp.logical_and(i * lanes + lane < u, ok),
                )

            b, above, at_b = find(need)
            prefix = jnp.where(d == 0, ((b ^ 128) << 24) >> 24, (prefix << 8) | b)
            return d + 1, prefix, need - above, at_b

        def radix():
            # Groups the row cannot see sink below every key it can.
            @plsc.parallel_loop(u // lanes, nblk * (block // lanes))
            def _(i):
                store(i, jnp.where(i * lanes + lane < u, load(i), _INT_MIN))

            # Until every key with the prefix is kept (at == need).
            d, prefix, need, at_b = lax.while_loop(
                lambda c: jnp.logical_and(c[0] < 4, c[3] > c[2]),
                digit_pass,
                (jnp.int32(0), jnp.int32(0), jnp.int32(budget), jnp.int32(1 << 30)),
            )
            kth = prefix << (32 - 8 * d)  # the least key with the prefix

            # `at_b` keys equal the k-th and its `need` lowest groups are
            # kept: the rest drop below it.
            @pl.when(at_b > need)
            def _():
                def body(i, seen):
                    s = load(i)
                    eq = s == kth
                    rank = plsc.cumsum(jnp.where(eq, 1, 0)) + seen
                    store(i, jnp.where(eq & (rank > need), kth - 1, s))
                    return seen + jnp.sum(jnp.where(eq, 1, 0))

                lax.fori_loop(0, nv, body, jnp.int32(0))

            return kth

        kth = lax.cond(over, radix, lambda: jnp.int32(0))

        # Lane l of vector j builds word `lanes * j + l` from groups
        # `32 * (lanes * j + l) + b`.
        @plsc.parallel_loop(0, nblk)
        def _(j):
            first = slot * gk + j * block + 32 * lane
            acc = jnp.zeros((lanes,), jnp.int32)
            for b in range(32):
                s = lax.bitcast_convert_type(
                    plsc.load_gather(keys_v, [first + b]), jnp.int32
                )
                acc = acc | jnp.where(
                    s >= kth, jnp.int32(np.uint32(1 << b).view(np.int32)), 0
                )
            words[pl.ds(j * lanes, lanes)] = acc

        # Every row keeps its own group; a row within the budget keeps all
        # it sees.
        @plsc.parallel_loop(0, width // lanes)
        def _(j):
            d = u - (j * lanes + lane) * 32  # bit of the own group, if in 0..31
            own = jnp.where((d >= 0) & (d < 32), jnp.int32(1) << jnp.clip(d, 0, 31), 0)
            low = jnp.where(
                d >= 31,
                -1,
                jnp.where(d < 0, 0, (jnp.int32(1) << jnp.clip(d + 1, 0, 31)) - 1),
            )
            chosen = jnp.where(j < nblk, words[pl.ds(j * lanes, lanes)], 0)
            words[pl.ds(j * lanes, lanes)] = jnp.where(over, chosen | own, low)

        pltpu.sync_copy(words, out_hbm.at[r, 0])

    head = meta_v[pl.ds(0, lanes)]
    first, end = head[0], head[1]
    mine = jnp.maximum(end - first - wid + workers - 1, 0) // workers

    @pl.when(mine > 0)
    def _():
        fetch(first + wid, 0, False)

    # With one row's buffer (long contexts), the next row's keys come after
    # the row instead of during it.
    single = keys_v.shape[0] == gk

    @pl.loop(0, mine)
    def _(it):
        r = first + wid + it * workers
        slot = 0 if single else it & 1

        if not single:

            @pl.when(it + 1 < mine)
            def _():
                fetch(r + workers, 1 - slot, False)

        fetch(r, slot, True)

        @pl.when(upper_of(r) >= 0)
        def _():
            row(r, slot)

        if single:

            @pl.when(it + 1 < mine)
            def _():
                fetch(r + workers, 0, False)


def select_words(
    keys: jax.Array,
    meta: jax.Array,
    *,
    width: int,
    budget: int,
    sc_info,
    buffers: int | None = None,
) -> jax.Array:
    """The best `budget` groups and the own group of the tokens `meta` names,
    as group bits.

    Args:
        keys: `[T + pad, 1, Gk]` f32 holding the bits of int32 sort keys (in the f32
            scores' order); a row's entries at or past its visible group
            count are ignored, and rows within the budget are not read. `Gk`
            is a multiple of `32 * lanes`.
        meta: `[META_HEAD + T]` int32: the first and the end token holding
            rows, `META_HEAD - 2` unused entries, then each token's visible
            group count (its own group), or -1 for a token that is not a
            row.
        width: Words per row, a multiple of the lanes.
        budget: Groups kept besides the own group.
        sc_info: The chip's `SparseCoreInfo`.
        buffers: Rows of keys a subcore holds: 2 (the next row's arrive during
            a row) where they fit (`fits`), else 1. By default the most that
            fit.

    Returns:
        `[T, 1, width]` int32, the rows' words written, others left
        unwritten; ties at the `budget`-th score keep the lowest groups.
    """
    tokens = meta.shape[0] - META_HEAD
    _, _, gk = keys.shape
    lanes = sc_info.num_lanes
    assert keys.dtype == jnp.float32, keys.dtype
    assert keys.shape[0] >= tokens, (keys.shape, tokens)
    assert gk % (32 * lanes) == 0 and width % lanes == 0, (gk, width, lanes)
    assert lanes <= META_HEAD, lanes
    workers = sc_info.num_cores * sc_info.num_subcores
    if buffers is None:
        buffers = 2 if fits(gk, width, tokens, sc_info) else 1
    assert buffers in (1, 2), buffers
    return core_map_helper.kernel(
        lambda *refs: _select_kernel(
            *refs,
            budget=budget,
            lanes=lanes,
            workers=workers,
            num_cores=sc_info.num_cores,
        ),
        out_type=jax.ShapeDtypeStruct((tokens, 1, width), jnp.int32),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        scratch_types=[
            pltpu.VMEM((buffers * gk,), jnp.float32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((width,), jnp.int32),
            pltpu.VMEM((META_HEAD + tokens,), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        # On a v6e, `plsc.cumsum` compiled only without the layout passes
        # (observed).
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        # No estimate: in xprof traces on a v6e, XLA waited for a call that
        # had an estimate right after it started, as if the estimate were the
        # call's latency.
        name="hy4_flash_indexpool_select_sc",
    )(
        # The vector subcores read HBM: on a v6e, XLA may otherwise leave a
        # small operand in the TensorCore's VMEM (observed).
        pltpu.with_memory_space_constraint(keys, pltpu.HBM),
        pltpu.with_memory_space_constraint(meta, pltpu.HBM),
    )

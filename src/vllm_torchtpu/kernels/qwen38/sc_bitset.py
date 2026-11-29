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
"""QSA selection bitset on the SparseCore, so its cost follows the selection count, not
how far apart the rows' selections lie. Kernel 1: each subcore scatters 16 query rows'
selected groups into a [words, 16] slab in its tile memory and stores the live words to
HBM. Kernel 2 interleaves the 16 slabs of each 256-row query block into its lane-dense
[words, 256] rows (16-lane slices of the TensorCore's (8, 128) HBM tiles cannot be DMA
targets)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.qwen38.baseline_kernels.tpu_info import tpu_info

LANES = 16
CW = 128  # words per chunk
I32 = jnp.int32
_PARAMS = pltpu.CompilerParams(disable_bounds_checks=True, needs_layout_passes=False)


def _worker() -> jax.Array:
    """This subcore's flat id."""
    sc = tpu_info().sparse_core
    assert sc is not None
    return lax.axis_index("core") * sc.num_subcores + lax.axis_index("subcore")


def _live_chunks(live_hbm, live_v, sem) -> jax.Array:
    copy = pltpu.make_async_copy(live_hbm, live_v, sem)
    copy.start()
    copy.wait()
    return live_v[pl.ds(0, LANES)][0]


def _scatter(
    g,
    sel_hbm,
    tail_hbm,
    slab_hbm,
    flags_hbm,
    sel_v,
    tail_v,
    acc,
    flag_v,
    sems,
    nchunk,
    *,
    k: int,
    tile_words: int,
    words: int,
):
    """Rows 16 g .. 16 g + 15: their [live words, 16] slab to HBM and their tile
    flags."""
    lane = lax.broadcasted_iota(I32, (LANES,), 0)
    zeros = jnp.zeros((LANES,), I32)
    ntile = nchunk * (CW // tile_words)
    ntiles = words // tile_words
    cin = [
        pltpu.make_async_copy(
            sel_hbm.at[pl.ds(g * LANES * k, LANES * k)], sel_v, sems.at[1]
        ),
        pltpu.make_async_copy(
            tail_hbm.at[pl.ds(g * 2 * LANES, 2 * LANES)], tail_v, sems.at[1]
        ),
    ]
    for c in cin:
        c.start()

    @plsc.parallel_loop(0, nchunk * CW, unroll=8)
    def _(w):
        acc[pl.ds(w * LANES, LANES)] = zeros

    for c in cin:
        c.wait()
    for r in range(LANES):

        @plsc.parallel_loop(0, k // LANES, unroll=8)
        def _(i, r=r):
            v = sel_v[pl.ds(r * k + i * LANES, LANES)]
            plsc.addupdate_scatter(
                acc,
                ((jnp.maximum(v, 0) >> 5) * LANES + r,),
                jnp.left_shift(jnp.int32(1), v & 31),
                mask=v >= 0,
            )

    @plsc.parallel_loop(0, 1)
    def _(i):  # the open tail group: one word / bit per row
        tw = tail_v[pl.ds(0, LANES)]
        plsc.addupdate_scatter(
            acc,
            (jnp.maximum(tw, 0) * LANES + lane,),
            tail_v[pl.ds(LANES, LANES)],
            mask=tw >= 0,
        )

    def out(c):
        return pltpu.make_async_copy(
            acc.at[pl.ds(c * CW * LANES, CW * LANES)],
            slab_hbm.at[pl.ds((g * words + c * CW) * LANES, CW * LANES)],
            sems.at[2],
        )

    @pl.loop(0, nchunk)
    def _(c):
        out(c).start()

    # Tile flags of these rows, 16 tiles per vector (one lane each); dead tiles 0.
    @pl.loop(0, ntiles // LANES)
    def _(tg):
        def flag(j, f):
            t = tg * LANES + j
            v = zeros
            for wd in range(tile_words):
                v = v | acc[pl.ds((t * tile_words + wd) * LANES, LANES)]
            return jnp.where(
                (lane == j) & (t < ntile),
                jnp.minimum(plsc.all_reduce_population_count(v != 0), 1),
                f,
            )

        flag_v[pl.ds(tg * LANES, LANES)] = lax.cond(
            tg * LANES < ntile,
            lambda: lax.fori_loop(0, LANES, flag, zeros),
            lambda: zeros,
        )

    fcopy = pltpu.make_async_copy(
        flag_v, flags_hbm.at[pl.ds(g * ntiles, ntiles)], sems.at[3]
    )
    fcopy.start()

    @pl.loop(0, nchunk)
    def _(c):
        out(c).wait()

    fcopy.wait()


def _scatter_kernel(
    sel_hbm,
    tail_hbm,
    live_hbm,
    slab_hbm,
    flags_hbm,
    sel_v,
    tail_v,
    live_v,
    acc,
    flag_v,
    sems,
    *,
    k: int,
    tile_words: int,
    words: int,
    waves: int,
    workers: int,
):
    nchunk = _live_chunks(live_hbm, live_v, sems.at[0])
    me = _worker()
    for wv in range(waves):
        _scatter(
            wv * workers + me,
            sel_hbm,
            tail_hbm,
            slab_hbm,
            flags_hbm,
            sel_v,
            tail_v,
            acc,
            flag_v,
            sems,
            nchunk,
            k=k,
            tile_words=tile_words,
            words=words,
        )


def _assemble_kernel(
    slab_hbm,
    live_hbm,
    bits_hbm,
    live_v,
    pieces,
    rows_v,
    sems,
    *,
    nblocks: int,
    words: int,
    slabs: int,
    rounds: int,
    workers: int,
):
    nchunk = _live_chunks(live_hbm, live_v, sems.at[0])
    halves = slabs * LANES // 128
    me = _worker()

    for rd in range(rounds):
        item = rd * workers + me

        @pl.when(item < nblocks * nchunk)
        def _(item=item):
            b, c = item // nchunk, item % nchunk
            cin = [
                pltpu.make_async_copy(
                    slab_hbm.at[
                        pl.ds(((b * slabs + j) * words + c * CW) * LANES, CW * LANES)
                    ],
                    pieces.at[pl.ds(j * CW * LANES, CW * LANES)],
                    sems.at[1],
                )
                for j in range(slabs)
            ]
            for cp in cin:
                cp.start()
            for cp in cin:
                cp.wait()

            @plsc.parallel_loop(0, CW, unroll=4)
            def _(r):
                for j in range(slabs):
                    rows_v[j // 8, r, pl.ds((j % 8) * LANES, LANES)] = pieces[
                        pl.ds((j * CW + r) * LANES, LANES)
                    ]

            outs = [
                pltpu.make_async_copy(
                    rows_v.at[h],
                    bits_hbm.at[b, pl.ds(c * CW, CW), pl.ds(h * 128, 128)],
                    sems.at[2],
                )
                for h in range(halves)
            ]
            for cp in outs:
                cp.start()
            for cp in outs:
                cp.wait()


@functools.partial(jax.jit, static_argnames=("words", "query_block", "tile_words"))
def selection_bitset_sc(
    blocks: jax.Array,
    tail_word: jax.Array,
    tail_bit: jax.Array,
    live_words: jax.Array,
    *,
    words: int,
    query_block: int,
    tile_words: int,
) -> tuple[jax.Array, jax.Array]:
    """(int32[nblocks, words, query_block] bitset, int32[nblocks, words / tile_words]
    tile flags) of selections blocks [T, k] (-1 empty, no repeats in a row) plus one
    tail word / bit per row (-1 / 0 none). Only words below live_words (rounded up to
    CW; every selected and tail word must be below it) are written: the others lie in
    unflagged tiles."""
    tokens, k = blocks.shape
    info = tpu_info().sparse_core
    if info is None:
        raise NotImplementedError("SparseCore is not available")
    workers = info.num_cores * info.num_subcores
    groups = tokens // LANES
    slabs = query_block // LANES
    if (
        tokens % query_block
        or query_block % 128
        or k % LANES
        or groups % workers
        or words % CW
        or CW % tile_words
        or (words // tile_words) % LANES
    ):
        raise ValueError(
            f"SparseCore bitset: {tokens=} {k=} {query_block=} {words=} "
            f"{tile_words=} do not tile over {workers} subcores"
        )
    nblocks = tokens // query_block
    ntiles = words // tile_words
    nchunk = jnp.clip((live_words + CW - 1) // CW, 1, words // CW).astype(I32)
    # Keep it a buffer: XLA folds a compile-time constant, which SparseCore cannot
    # address.
    live = lax.optimization_barrier(jnp.broadcast_to(nchunk, (LANES,)))
    tail = jnp.concatenate(
        [tail_word.reshape(groups, LANES), tail_bit.reshape(groups, LANES)], 1
    )
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
    )
    scatter_scratch = (
        pltpu.VMEM((LANES * k,), I32),
        pltpu.VMEM((2 * LANES,), I32),
        pltpu.VMEM((LANES,), I32),
        pltpu.VMEM((words * LANES,), I32),
        pltpu.VMEM((ntiles,), I32),
    )
    scatter: Callable[..., object] = pl.kernel(
        functools.partial(
            _scatter_kernel,
            k=k,
            tile_words=tile_words,
            words=words,
            waves=groups // workers,
            workers=workers,
        ),
        out_type=(
            jax.ShapeDtypeStruct((groups * words * LANES,), I32),
            jax.ShapeDtypeStruct((groups * ntiles,), I32),
        ),
        mesh=mesh,
        scratch_types=scatter_scratch + (pltpu.SemaphoreType.DMA((4,)),),
        compiler_params=_PARAMS,
        name="qsa_selection_bitset_sc_scatter",
    )
    slab, flags = cast(
        tuple[jax.Array, jax.Array],
        scatter(blocks.astype(I32).reshape(-1), tail.reshape(-1), live),
    )
    assemble: Callable[..., object] = pl.kernel(
        functools.partial(
            _assemble_kernel,
            nblocks=nblocks,
            words=words,
            slabs=slabs,
            rounds=-(-nblocks * (words // CW) // workers),
            workers=workers,
        ),
        out_type=jax.ShapeDtypeStruct((nblocks, words, query_block), I32),
        mesh=mesh,
        scratch_types=(
            pltpu.VMEM((LANES,), I32),
            pltpu.VMEM((slabs * CW * LANES,), I32),
            pltpu.VMEM((query_block // 128, CW, 128), I32),
            pltpu.SemaphoreType.DMA((3,)),
        ),
        compiler_params=_PARAMS,
        name="qsa_selection_bitset_sc_rows",
    )
    bits = cast(jax.Array, assemble(slab, live))
    return bits, jnp.max(flags.reshape(nblocks, slabs, ntiles), axis=1)

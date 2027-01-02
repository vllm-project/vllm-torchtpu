# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Index scoring of a long request's 256-row chunks on ranks that would wait.

A donor's keys and guest rows reach up to three helpers at the head of a layer
(`shared_rows`), each helper scores and selects its guest chunks among its own,
and the ids return (`shared_ids`). Every remote write lands in an output of the
kernel that waits for it, so XLA orders every reader behind it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.deepseek_v41.indexer import pipeline_consume

from .fp8.cache import PAGE_ROWS, PackedFP8Layout

ROWS, CHUNK = 2048, 256
CHUNKS = ROWS // CHUNK
# A donor's lanes: the chip's other die, the X and the Y neighbour.
LANES = 3
GUESTS = 2  # chunks a helper scores at most, all from one donor; one a SparseCore
PAGES = 3072  # Index-K pages of 128 keys a helper has room for: six key tiles
KEY_TOKENS = 2  # context tokens a key covers
LANDING = PackedFP8Layout(PAGES, 40)  # 40 rows: every page starts on 4 KiB

# A rank's words in a step's plan (`dsv41_shared_scoring.plan`); all zero: no rank
# moves a chunk. MOVES is 1 on every rank if any does. The moved chunks are of
# the request in row ROW of the page table, whose first KEY_PAGES pages go to
# each lane with GIVE > 0 chunks, chunk FIRST on; a lane with TAKE > 0 brings
# that many chunks and KEY_PAGES pages. ORDER is the order this rank scores its
# own chunks in, BACK where a chunk's ids are among the returned ones, or -1.
MOVES, ROW, KEY_PAGES, GIVE, FIRST, TAKE, ORDER, BACK = 0, 1, 2, 3, 6, 9, 12, 20
WORDS = 32
# Forward-context key (`additional_kwargs`) of the words, an int32 tensor.
PLAN = "tpu_dsv41_shared_scoring_plan"

_IN_FLIGHT = 32  # pages a lane has under way


@dataclass(frozen=True)
class Plan:
    """This rank's words, on a mesh axis whose ranks reach their other die, X and
    Y neighbour by xor with `masks`."""

    words: jax.Array
    axis: str
    masks: tuple[int, int, int]


def _exchange(
    plan: Plan,
    name: str,
    collective_id: int,
    gives: int,
    takes: int,
    rows: int,
    place: Callable[[Any, int, Any], tuple[Any, Any]],
    sources: tuple[jax.Array, ...],
    keys: tuple[jax.Array, jax.Array, PackedFP8Layout] | None = None,
) -> tuple[jax.Array, ...]:
    """Send chunks of `sources` to the lanes `gives` names, into the receivers'
    outputs of `rows` rows; `place(words, lane, core)` is the chunk's first row on
    either side. `keys` (page ids, pool, its layout): the pages follow, into one
    more output. SparseCore c trades chunk c and every other page with core c.
    """
    outs = [jax.ShapeDtypeStruct((rows, *x.shape[1:]), x.dtype) for x in sources]
    operands = [plan.words, *sources]
    scratch = [
        pltpu.SMEM((WORDS,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((LANES,)),
        pltpu.SemaphoreType.DMA((LANES,)),
    ]
    if keys is not None:
        ids, pool, layout = keys
        operands += [ids, pool]
        outs.append(jax.ShapeDtypeStruct((PAGES * LANDING.page_stride, 128), jnp.int32))
        scratch.append(pltpu.SMEM((PAGES,), jnp.int32))

    def kernel(*refs):
        words_hbm, *refs = refs
        sent_refs, refs = refs[: len(operands) - 1], refs[len(operands) - 1 :]
        out_refs, (w, loaded, sent, got, *ids) = refs[: len(outs)], refs[len(outs) :]
        pltpu.async_copy(words_hbm, w, loaded).wait()
        core, rank = lax.axis_index("sc"), lax.axis_index(plan.axis)
        peers = [{plan.axis: rank ^ mask, "sc": core} for mask in plan.masks]
        pages = 0
        if keys is not None:
            pltpu.async_copy(sent_refs[-2], ids[0], loaded).wait()
            pages = (w[KEY_PAGES] + 1 - core) // 2

        def each(word, act):
            for lane in range(LANES):
                pl.when(w[word + lane] > 0)(lambda lane=lane: act(lane))

        # A rank may write once its receivers run this kernel. The barrier semaphore
        # outlives the kernel, so a receiver may be early; with a semaphore of the
        # kernel's own, XLA adds a barrier over all ranks (406 us idle).
        ready = pltpu.get_barrier_semaphore()
        each(takes, lambda lane: pl.semaphore_signal(ready, device_id=peers[lane]))
        each(gives, lambda lane: pl.semaphore_wait(ready))

        def copy(lane, source, target):
            return pltpu.make_async_remote_copy(
                source, target, sent.at[lane], got.at[lane], peers[lane]
            )

        def page(lane, i):
            i = 2 * i + core
            leaves = ids[0][i] * layout.page_stride + layout.page_offset
            return copy(
                lane,
                sent_refs[-1].at[pl.ds(leaves, PAGE_ROWS)],
                out_refs[-1].at[pl.ds(i * LANDING.page_stride, PAGE_ROWS)],
            )

        def chunk(lane, source, target):
            leaves, lands = place(w, lane, core)
            return copy(
                lane, source.at[pl.ds(leaves, CHUNK)], target.at[pl.ds(lands, CHUNK)]
            )

        def chunks(word, act):
            def lane_chunks(lane):
                @pl.when(w[word + lane] > core)
                def _():
                    for source, target in zip(sent_refs[: len(sources)], out_refs):
                        act(chunk(lane, source, target))

            each(word, lane_chunks)

        def send(i, _):
            def one(lane):
                pl.when(i >= _IN_FLIGHT)(lambda: page(lane, 0).wait_send())
                pl.when(i < pages)(lambda: page(lane, i).start())

            each(gives, one)

        chunks(gives, lambda dma: dma.start())
        if keys is not None:
            lax.fori_loop(0, pages + _IN_FLIGHT, send, None)
            each(
                takes,
                lambda lane: lax.fori_loop(
                    0, pages, lambda i, _: page(lane, i).wait_recv(), None
                ),
            )
        chunks(takes, lambda dma: dma.wait_recv())
        chunks(gives, lambda dma: dma.wait_send())

    call = pl.kernel(
        kernel,
        out_type=tuple(outs),
        mesh=plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=2),
        scratch_types=tuple(scratch),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, collective_id=collective_id
        ),
        name=name,
    )
    with jax.named_scope(name):  # `moe_schedule` finds the offload by it
        return call(*operands)


def select_and_consume(
    plan: Plan,
    own: tuple,
    score: Callable,
    select: Callable,
    consume: Callable,
    state: tuple[jax.Array, Any],
) -> tuple[jax.Array, Any]:
    """`pipeline_consume` over this rank's 2,048 rows and its guests'.

    `own` is what `score` and `select` read a site's rows from: ((queries, weights,
    lengths), key banks, page table, its row starts, layout). Own chunks are scored
    in the plan's order, guests third and fourth: the first two hide the exchange of
    the keys, and the ids return under the sixth score. From the fifth site on the
    consumer takes its chunks in row order, as without a plan.

    `state` is (selected IDs [2048, topk], the consumer's own).
    """
    words = plan.words
    rows, (pool,), table, starts, layout = own
    q, weights, lengths = rows
    *guest, landing = _exchange(
        plan,
        "shared_rows",
        7,
        GIVE,
        TAKE,
        GUESTS * CHUNK,
        lambda w, lane, core: ((w[FIRST + lane] + core) * CHUNK, core * CHUNK),
        rows,
        (
            lax.dynamic_index_in_dim(table, words[ROW], keepdims=False)[:PAGES],
            pool,
            layout,
        ),
    )
    back = words[BACK : BACK + CHUNKS]
    own = ((q, weights, jnp.where(jnp.repeat(back >= 0, CHUNK), 0, lengths)), *own[1:])
    # Without a guest the exchange leaves its outputs unwritten.
    taken = CHUNK * words[TAKE : TAKE + LANES].sum()
    guest[2] = jnp.where(jnp.arange(GUESTS * CHUNK) < taken, guest[2], 0)
    columns = jnp.arange(table.shape[1], dtype=jnp.int32)
    guests = (
        tuple(guest),
        (landing,),
        jnp.where(columns < PAGES, columns, -1)[None],
        jnp.array([0, GUESTS * CHUNK], jnp.int32),
        LANDING,
    )
    first, second, *rest, last = CHUNK * words[ORDER : ORDER + CHUNKS]
    half = CHUNK // 2  # as the served pipeline ends
    sites = [
        (first, CHUNK, own),
        (second, CHUNK, own),
        (0, CHUNK, guests),
        (CHUNK, CHUNK, guests),
        *((start, CHUNK, own) for start in rest),
        (last, half, own),
        (last + half, half, own),
    ]
    # Site -> the rows consumed behind it, in the tiles of the served pipeline: the
    # attention of 256 rows and of twice 128 can differ in the last bit. The last own
    # chunk may be the sixth in row order, so the last three wait for all.
    tiles = [(start, CHUNK) for start in range(0, ROWS - CHUNK, CHUNK)]
    tiles += [(ROWS - CHUNK, half), (ROWS - half, half)]
    ready = {4 + i: tiles[i : i + 1] for i in range(5)} | {len(sites) - 1: tiles[5:]}

    def consume_site(start, selected, state, following):
        site, returned, (ids, inner) = state
        if site == 2:
            returned = selected
        elif site == 3:
            (returned,) = _exchange(
                plan,
                "shared_ids",
                8,
                TAKE,
                GIVE,
                LANES * GUESTS * CHUNK,
                lambda _, lane, core: (core * CHUNK, (lane * GUESTS + core) * CHUNK),
                (jnp.concatenate([returned, selected]),),
            )
        else:
            ids = lax.dynamic_update_slice_in_dim(ids, selected, start, 0)
        for start, size in ready.get(site, ()):
            chunk, row = divmod(start, CHUNK)
            brought = lax.dynamic_slice_in_dim(
                returned, CHUNK * jnp.maximum(back[chunk], 0) + row, size
            )
            chosen = jnp.where(back[chunk] >= 0, brought, ids[start : start + size])
            (ids, inner), following = consume(start, chosen, (ids, inner), following)
        return (site + 1, returned, (ids, inner)), following

    return pipeline_consume(sites, score, select, consume_site, (0, None, state))[-1]

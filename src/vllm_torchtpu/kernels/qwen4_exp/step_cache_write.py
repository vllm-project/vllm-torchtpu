# SPDX-License-Identifier: Apache-2.0
"""One Pallas call for a decode step's QSA cache writes into the unified pool.

`write_step_cache` runs, in this order, what `write_main_rows`,
`write_compressed_pairs_unique` and `write_ring_and_tags` run as three calls on the
same aliased pool. Each phase's DMAs finish before the next phase starts, so a
region two phases share ends with the bytes of the three calls in sequence.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import typed_ldst
from vllm_torchtpu.kernels.qwen4_exp.cache_regions import region_rows
from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
    list_pair_writers,
    main_row_copies,
    pair_writers_unique,
    write_listed_pairs,
)


def write_step_cache(pool, main, pairs, ring):
    """`write_ring_and_tags(write_compressed_pairs_unique(write_main_rows(pool,
    *main), *pairs), *ring)` in one call.

    main: `(rows, page, offsets)` of `write_main_rows` (rows `page >= len(pool)` are
      dropped). pairs: `(pair, write, mask, values)` of `write_compressed_pairs`
      (pair `p` is pool row `p % pool.shape[1]` of page `p // pool.shape[1]`).
    ring: `(ring, tags, ids)` of `write_ring_and_tags` (ids `<= 0` are skipped).
    """
    rows, page, offsets = main
    pair, write, mask, values = pairs
    ring, tags, ids = ring
    if rows.shape[1:] != pool.shape[2:] or rows.dtype != pool.dtype:
        raise ValueError("main KV rows must be whole pool rows")
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    width = pool.shape[-1]
    assert pool.shape[2:] == (1, packing, width), "a compressed pair is one pool row"
    block = pool.shape[1]
    n_pair, n_ring = len(pair), len(ring)

    pair = pair.astype(jnp.int32)
    mask = mask.astype(jnp.int32)

    ring_elements, tag_elements = ring.shape[-1], tags.shape[-1]
    ring_tokens, ring_rows = region_rows(pool, ring_elements, ring.dtype)
    tag_tokens, tag_rows = region_rows(pool, tag_elements, tags.dtype)
    tokens = ring_tokens + tag_tokens
    assert tokens <= block
    ring = jnp.pad(ring, ((0, 0), (0, ring_rows * width - ring_elements))).reshape(
        n_ring, ring_rows, width
    )
    tags = jnp.pad(tags, ((0, 0), (0, tag_rows * width - tag_elements))).reshape(
        n_ring, tag_rows, width
    )

    def kernel(
        page_ref,
        offset_ref,
        unique_ref,
        write_ref,
        pair_ref,
        smask_ref,
        ids_ref,
        rows_ref,
        vmask_ref,
        values_ref,
        ring_ref,
        tags_ref,
        _old,
        out,
        buf,
        order,
        ring_staged,
        tags_staged,
        sems,
    ):
        each_main = main_row_copies(rows_ref, out, page_ref, offset_ref, sems.at[0])
        each_main(lambda copy: copy.start())
        # Independent of the pool: overlaps the main rows' DMAs.
        count = list_pair_writers(write_ref, order)
        typed_ldst.store_typed(ring_staged, ring_ref[...])
        typed_ldst.store_typed(tags_staged, tags_ref[...])
        each_main(lambda copy: copy.wait())

        write_listed_pairs(
            unique_ref,
            order,
            count,
            smask_ref,
            vmask_ref,
            values_ref,
            buf,
            lambda i: out.at[pair_ref[i] // block, pair_ref[i] % block, 0],
            sems.at[1],
        )

        def each_ring(action):
            def run(lane):
                @pl.when(ids_ref[lane] > 0)
                def _():
                    target = out.at[ids_ref[lane]]
                    action(
                        pltpu.make_async_copy(
                            ring_staged.at[lane],
                            target.at[pl.ds(0, ring_tokens)],
                            sems.at[2],
                        )
                    )
                    action(
                        pltpu.make_async_copy(
                            tags_staged.at[lane],
                            target.at[pl.ds(ring_tokens, tag_tokens)],
                            sems.at[3],
                        )
                    )

            def body(lane, carry):
                run(lane)
                return carry

            jax.lax.fori_loop(0, n_ring, body, 0)

        each_ring(lambda copy: copy.start())
        each_ring(lambda copy: copy.wait())

    def full(x):
        return pl.BlockSpec(x.shape, lambda *_: (0,) * x.ndim)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(),
            in_specs=[
                full(rows),
                full(mask),
                full(values),
                full(ring),
                full(tags),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((n_pair, packing, width), pool.dtype),
                pltpu.SMEM((n_pair,), jnp.int32),
                pltpu.VMEM((n_ring, ring_tokens, *pool.shape[2:]), pool.dtype),
                pltpu.VMEM((n_ring, tag_tokens, *pool.shape[2:]), pool.dtype),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={12: 0},
        name="qwen4_exp_step_cache_write",
    )(
        page.astype(jnp.int32),
        offsets.astype(jnp.int32),
        pair_writers_unique(pair, write),
        write.astype(jnp.int32),
        pair,
        mask,
        ids.astype(jnp.int32),
        rows,
        mask,
        values,
        ring,
        tags,
        pool,
    )


def write_verify_step_cache(
    pool,
    rows,
    keys,
    raw,
    ring,
    tags,
    context,
    live,
    positions,
    main_pages,
    pair,
    ring_ids,
    conflicts,
    *,
    ratio,
):
    """`write_step_cache` of a uniform verify step whose window is one compression
    group (`ratio` tokens per request): each live request writes its main rows, one
    compressed pair per layer (the group its window completes) and its ring rows and
    tags, updated here; row addresses, ring lanes and pair halves follow from its
    context.

    rows: `[G * Bq, ...]` whole pool rows, row `g * Bq + q * ratio + m` token `m` of
      request `q` in main group `g` (only live requests' rows are read).
    keys: `[R * L, 1, width]` BF16, item `i = q * L + o`: the completed key
      (zero-padded) of layer `o`, request `q`. raw: `[R * L, ratio, index_dim]` the
      step's raw indexer keys, the ring lanes' new rows. ring / tags: `[R * L, ...]`
      the rows and tags read before the step (tags `[lanes, 2]`: position, 0).
    context / live: `[R]` int32. positions: the step's token positions.
    main_pages: `[2, G, R]` flat, the main pages of block columns `context // block`
      and the next one (rows of pages `>= len(pool)` are dropped). pair: `[R * L]`,
      the pair `page * block + row` item `i`'s group lands in. ring_ids: `[R * L]`
      (`<= 0` skipped). conflicts: `[1]` int32, bit 0: two live pairs share a row,
      bit 1: a main, pair and ring page of live requests meet. With neither, every
      phase's DMAs run at once (no region is written twice, so the order is
      unobservable); otherwise the phases run in `write_step_cache`'s order (pairs
      one after another when two share a row).
    """
    n_items, n_req = len(pair), len(context)
    n_groups = len(main_pages) // (2 * n_req)
    bq = len(rows) // n_groups
    if rows.shape[1:] != pool.shape[2:] or rows.dtype != pool.dtype:
        raise ValueError("main KV rows must be whole pool rows")
    packing = 4 if pool.dtype == jnp.float8_e4m3fn else 2
    width = pool.shape[-1]
    assert pool.shape[2:] == (1, packing, width), "a compressed pair is one pool row"
    assert keys.shape == (n_items, 1, width), keys.shape
    assert raw.shape[:2] == (n_items, ratio) and n_items % n_req == 0, raw.shape
    block, pages = pool.shape[1], pool.shape[0]
    n_layers = n_items // n_req
    assert n_layers <= block, (n_layers, block)  # `wait_pairs`' stand-in rows
    lanes, dim = tags.shape[-1] // 2, raw.shape[-1]
    assert ring.shape[-1] == lanes * dim and width % dim == 0 and lanes >= ratio

    ring_elements, tag_elements = ring.shape[-1], tags.shape[-1]
    ring_tokens, ring_rows = region_rows(pool, ring_elements, ring.dtype)
    tag_tokens, tag_rows = region_rows(pool, tag_elements, tags.dtype)
    assert ring_tokens + tag_tokens <= block
    ring = jnp.pad(ring, ((0, 0), (0, ring_rows * width - ring_elements))).reshape(
        n_items, ring_rows, width
    )
    tags = jnp.pad(tags, ((0, 0), (0, tag_rows * width - tag_elements))).reshape(
        n_items, tag_rows, width
    )

    def kernel(
        ctx_ref,
        live_ref,
        pos_ref,
        page_ref,
        pair_ref,
        ids_ref,
        conflict_ref,
        rows_ref,
        keys_ref,
        raw_ref,
        ring_ref,
        tags_ref,
        _old,
        out,
        buf,
        ring_staged,
        tags_staged,
        sems,
    ):
        def each_request(fn):
            def body(q, carry):
                @pl.when(live_ref[q] != 0)
                def _():
                    fn(q)

                return carry

            jax.lax.fori_loop(0, n_req, body, 0)

        def each_item(fn):
            def request(q):
                for o in range(n_layers):
                    fn(q * n_layers + o, q)

            each_request(request)

        def each_item_layer_major(fn):  # `write_step_cache`'s writer order
            for o in range(n_layers):
                each_request(lambda q, o=o: fn(q * n_layers + o, q))

        def main_copies(action):
            # A request's rows in one page are consecutive: one DMA unless the window
            # crosses into the next block column.
            def request(q):
                first = ctx_ref[q] % block
                for g in range(n_groups):
                    src = g * bq + q * ratio
                    page0 = page_ref[g * n_req + q]

                    @pl.when((first + ratio <= block) & (page0 < pages))
                    def _(*, src=src, page0=page0):
                        action(
                            pltpu.make_async_copy(
                                rows_ref.at[pl.ds(src, ratio)],
                                out.at[page0, pl.ds(first, ratio)],
                                sems.at[0],
                            )
                        )

                    @pl.when(first + ratio > block)
                    def _(*, g=g, src=src, page0=page0):
                        page1 = page_ref[(n_groups + g) * n_req + q]
                        for m in range(ratio):
                            page = jnp.where(first + m >= block, page1, page0)

                            @pl.when(page < pages)
                            def _(*, m=m, page=page):
                                action(
                                    pltpu.make_async_copy(
                                        rows_ref.at[pl.ds(src + m, 1)],
                                        out.at[page, pl.ds((first + m) % block, 1)],
                                        sems.at[0],
                                    )
                                )

            each_request(request)

        def update_ring(q):
            # Lane l holds position p % lanes == l: the window's token m goes to lane
            # (ctx + m) % lanes; the others keep their rows (zeros / -1 tags when the
            # request has no context, as `_indexer_updates` reads them).
            ctx = ctx_ref[q]
            have = ctx > 0
            items = pl.ds(q * n_layers, n_layers)
            shape = (n_layers, ring_rows, width)
            lane = (
                jax.lax.broadcasted_iota(jnp.int32, shape, 1) * (width // dim)
                + jax.lax.broadcasted_iota(jnp.int32, shape, 2) // dim
            )
            new = jnp.where(have, ring_ref[items], jnp.zeros(shape, ring.dtype))
            for m in range(ratio):
                row = jnp.tile(raw_ref[items, m : m + 1, :], (1, 1, width // dim))
                new = jnp.where(lane == (ctx + m) % lanes, row, new)
            ring_ref[items] = new
            shape = (n_layers, tag_rows, width)
            e = jax.lax.broadcasted_iota(
                jnp.int32, shape, 1
            ) * width + jax.lax.broadcasted_iota(jnp.int32, shape, 2)
            d = (e // 2 - ctx % lanes + lanes) % lanes
            position = jnp.zeros(shape, jnp.int32)
            for m in range(ratio):
                position = jnp.where(d == m, pos_ref[q * ratio + m], position)
            old = tags_ref[items]
            tag = jnp.where(
                d < ratio, jnp.where(e % 2 == 0, position, 0), jnp.where(have, old, -1)
            )
            tags_ref[items] = jnp.where(e < tag_elements, tag, old)

        def pair_copy(i, read):
            target = out.at[pair_ref[i] // block, pair_ref[i] % block, 0]
            return pltpu.make_async_copy(
                *((target, buf.at[i]) if read else (buf.at[i], target)), sems.at[1]
            )

        bf = buf.bitcast(jnp.bfloat16) if buf.dtype != jnp.bfloat16 else buf

        def merge(q):
            # The group's half of the request's pairs: the other half holds an earlier
            # or a later group, never this step's.
            items = pl.ds(q * n_layers, n_layers)
            half = (ctx_ref[q] // ratio) % 2
            keep = jax.lax.broadcasted_iota(jnp.int32, (n_layers, 2, width), 1) == half
            bf[items] = jnp.where(keep, keys_ref[items], bf[items])

        def merge_one(i, q):
            half = (ctx_ref[q] // ratio) % 2
            keep = jax.lax.broadcasted_iota(jnp.int32, (2, width), 0) == half
            bf[i] = jnp.where(keep, keys_ref[i], bf[i])

        def ring_copies(action):
            def item(i, q):
                @pl.when(ids_ref[i] > 0)
                def _():
                    target = out.at[ids_ref[i]]
                    action(
                        pltpu.make_async_copy(
                            ring_staged.at[i],
                            target.at[pl.ds(0, ring_tokens)],
                            sems.at[2],
                        )
                    )
                    action(
                        pltpu.make_async_copy(
                            tags_staged.at[i],
                            target.at[pl.ds(ring_tokens, tag_tokens)],
                            sems.at[3],
                        )
                    )

            each_item(item)

        def start(copy):
            copy.start()

        def wait(copy):
            copy.wait()

        def read_pairs(action):
            each_item(lambda i, q: action(pair_copy(i, True)))

        def write_pairs(action):
            each_item(lambda i, q: action(pair_copy(i, False)))

        def wait_pairs(read):
            # A request's pair copies are equal-sized on one semaphore: one wait for
            # all of them.
            def request(q):
                rows = out.at[0, pl.ds(0, n_layers), 0]
                local = buf.at[pl.ds(q * n_layers, n_layers)]
                pltpu.make_async_copy(
                    *((rows, local) if read else (local, rows)), sems.at[1]
                ).wait()

            each_request(request)

        concurrent = conflict_ref[0] == 0

        @pl.when(concurrent)
        def _():
            read_pairs(start)

        main_copies(start)
        # Independent of the pool: overlaps the DMAs in flight. The live items' rows are
        # updated in their input blocks.
        each_request(update_ring)
        typed_ldst.store_typed(ring_staged, ring_ref[...])
        typed_ldst.store_typed(tags_staged, tags_ref[...])

        @pl.when(concurrent)
        def _():
            ring_copies(start)
            wait_pairs(True)
            each_request(merge)
            write_pairs(start)
            main_copies(wait)
            ring_copies(wait)
            wait_pairs(False)

        @pl.when(~concurrent)
        def _():
            main_copies(wait)

            @pl.when(conflict_ref[0] % 2 == 0)
            def _():
                read_pairs(start)
                wait_pairs(True)
                each_request(merge)
                write_pairs(start)
                wait_pairs(False)

            @pl.when(conflict_ref[0] % 2 != 0)
            def _():
                def ordered(i, q):
                    pair_copy(i, True).start()
                    pair_copy(i, True).wait()
                    merge_one(i, q)
                    pair_copy(i, False).start()
                    pair_copy(i, False).wait()

                each_item_layer_major(ordered)

            ring_copies(start)
            ring_copies(wait)

    def full(x):
        return pl.BlockSpec(x.shape, lambda *_: (0,) * x.ndim)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(),
            in_specs=[
                full(rows),
                full(keys),
                full(raw),
                full(ring),
                full(tags),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((n_items, packing, width), pool.dtype),
                pltpu.VMEM((n_items, ring_tokens, *pool.shape[2:]), pool.dtype),
                pltpu.VMEM((n_items, tag_tokens, *pool.shape[2:]), pool.dtype),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={12: 0},
        name="qwen4_exp_verify_cache_write",
    )(
        context.astype(jnp.int32),
        live.astype(jnp.int32),
        positions.astype(jnp.int32),
        main_pages.astype(jnp.int32),
        pair.astype(jnp.int32),
        ring_ids.astype(jnp.int32),
        conflicts.astype(jnp.int32),
        rows,
        keys,
        raw,
        ring,
        tags,
        pool,
    )

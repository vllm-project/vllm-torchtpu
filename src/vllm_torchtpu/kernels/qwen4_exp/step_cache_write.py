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


def _each(count, fn):
    def body(i, carry):
        fn(i)
        return carry

    jax.lax.fori_loop(0, count, body, 0)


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
    pages, block = pool.shape[:2]
    n_main, n_pair, n_ring = len(rows), len(pair), len(ring)

    write = write.astype(jnp.bool_)
    pair = pair.astype(jnp.int32)
    mask = mask.astype(jnp.int32)
    dup = (pair[:, None] == pair[None, :]) & write[:, None] & write[None, :]
    unique = ~jnp.any(dup & ~jnp.eye(n_pair, dtype=jnp.bool_))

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

    def kernel(page_ref, offset_ref, unique_ref, write_ref, pair_ref, smask_ref, ids_ref,
               rows_ref, vmask_ref, values_ref, ring_ref, tags_ref, _old, out,
               buf, order, ring_staged, tags_staged, sems):
        def main_copy(i):
            return pltpu.make_async_copy(
                rows_ref.at[pl.ds(i, 1)],
                out.at[page_ref[i], pl.ds(offset_ref[i], 1)],
                sems.at[0],
            )

        def if_main(fn):
            def run(i):
                @pl.when(page_ref[i] < pages)
                def _():
                    fn(i)

            return run

        # Equal-sized copies share one semaphore per phase: each wait retires one.
        _each(n_main, if_main(lambda i: main_copy(i).start()))

        # Independent of the pool: overlaps the main rows' DMAs.
        def listed(i, count):
            order[count] = i  # kept only if row i writes
            return count + (write_ref[i] != 0).astype(jnp.int32)

        count = jax.lax.fori_loop(0, n_pair, listed, jnp.int32(0))
        typed_ldst.store_typed(ring_staged, ring_ref[...])
        typed_ldst.store_typed(tags_staged, tags_ref[...])

        _each(n_main, if_main(lambda i: main_copy(i).wait()))

        bf = buf.bitcast(jnp.bfloat16) if pool.dtype != jnp.bfloat16 else buf

        def partial(i):
            return (smask_ref[i, 0] == 0) | (smask_ref[i, 1] == 0)

        def pair_copy(i, read):
            src = out.at[pair_ref[i] // block, pair_ref[i] % block, 0]
            dst = buf.at[i]
            return pltpu.make_async_copy(*((src, dst) if read else (dst, src)), sems.at[1])

        def each_writer(fn):
            _each(count, lambda k: fn(order[k]))

        def if_partial(fn):
            def run(i):
                @pl.when(partial(i))
                def _():
                    fn(i)

            return run

        def merge_row(i):
            sub = jnp.broadcast_to(jnp.arange(2)[:, None], (2, width))
            keep = jnp.where(sub == 0, vmask_ref[i, 0], vmask_ref[i, 1]) != 0
            bf[i] = jnp.where(keep, values_ref[i], bf[i])

        @pl.when(unique_ref[0] != 0)
        def concurrent():
            each_writer(if_partial(lambda i: pair_copy(i, True).start()))
            each_writer(if_partial(lambda i: pair_copy(i, True).wait()))
            each_writer(merge_row)
            each_writer(lambda i: pair_copy(i, False).start())
            each_writer(lambda i: pair_copy(i, False).wait())

        @pl.when(unique_ref[0] == 0)
        def ordered():
            def row(i):
                @pl.when(partial(i))
                def _():
                    pair_copy(i, True).start()
                    pair_copy(i, True).wait()

                merge_row(i)
                pair_copy(i, False).start()
                pair_copy(i, False).wait()

            each_writer(row)

        def ring_copies(lane):
            target = out.at[ids_ref[lane]]
            return (
                pltpu.make_async_copy(
                    ring_staged.at[lane], target.at[pl.ds(0, ring_tokens)], sems.at[2]
                ),
                pltpu.make_async_copy(
                    tags_staged.at[lane], target.at[pl.ds(ring_tokens, tag_tokens)],
                    sems.at[3],
                ),
            )

        def each_ring(fn):
            def run(lane):
                @pl.when(ids_ref[lane] > 0)
                def _():
                    for copy in ring_copies(lane):
                        fn(copy)

            _each(n_ring, run)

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
        page.astype(jnp.int32), offsets.astype(jnp.int32),
        unique.astype(jnp.int32).reshape(1), write.astype(jnp.int32), pair, mask,
        ids.astype(jnp.int32), rows, mask, values, ring, tags, pool,
    )

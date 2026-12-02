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

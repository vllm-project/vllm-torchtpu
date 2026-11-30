# SPDX-License-Identifier: Apache-2.0
"""Typed QSA ring/tag I/O with one batch of outstanding DMAs per tile."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import typed_ldst
from vllm_torchtpu.models.qwen4_exp.exp.kernels.cache_regions import region_rows
from vllm_torchtpu.models.qwen4_exp.exp.kernels.tuned_block_sizes import (
    get_ring_tag_dma_batch,
)


def read_ring_and_tags(
    pool: jax.Array, ids: jax.Array, ring_elements: int, tag_elements: int
) -> tuple[jax.Array, jax.Array]:
    """Read adjacent BF16 ring/int32 tags; inactive IDs read the null page."""
    count = len(ids)
    ring_tokens, ring_rows = region_rows(pool, ring_elements, jnp.bfloat16)
    tag_tokens, tag_rows = region_rows(pool, tag_elements, jnp.int32)
    tokens = ring_tokens + tag_tokens
    payload = tuple(pool.shape[2:])
    lanes = pool.shape[-1]
    batch = get_ring_tag_dma_batch(
        pool, count, ring_elements=ring_elements, tag_elements=tag_elements
    )
    if not envs.VLLM_TPU_QSA_STATE_COALESCE:

        def kernel_plain(indices, source, ring_out, tags_out, staged, semaphores):
            first = pl.program_id(0) * batch
            for lane in range(batch):
                pltpu.make_async_copy(
                    source.at[jnp.maximum(indices[first + lane], 0), pl.ds(0, tokens)],
                    staged.at[lane],
                    semaphores.at[lane],
                ).start()
            for lane in range(batch):
                pltpu.make_async_copy(
                    source.at[jnp.maximum(indices[first + lane], 0), pl.ds(0, tokens)],
                    staged.at[lane],
                    semaphores.at[lane],
                ).wait()
                ring_out[lane] = typed_ldst.load_typed(
                    staged.at[lane, pl.ds(0, ring_tokens)], view_dtype=jnp.bfloat16
                )
                tags_out[lane] = typed_ldst.load_typed(
                    staged.at[lane, pl.ds(ring_tokens, tag_tokens)],
                    view_dtype=jnp.int32,
                )

        ring, tags = pl.pallas_call(
            kernel_plain,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(count // batch,),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                out_specs=[
                    pl.BlockSpec((batch, ring_rows, lanes), lambda i, *_: (i, 0, 0)),
                    pl.BlockSpec((batch, tag_rows, lanes), lambda i, *_: (i, 0, 0)),
                ],
                scratch_shapes=[
                    pltpu.VMEM((batch, tokens, *payload), pool.dtype),
                    pltpu.SemaphoreType.DMA((batch,)),
                ],
            ),
            out_shape=[
                jax.ShapeDtypeStruct((count, ring_rows, lanes), jnp.bfloat16),
                jax.ShapeDtypeStruct((count, tag_rows, lanes), jnp.int32),
            ],
            name="qwen4_exp_ring_tags_batched_read",
        )(ids, pool)
        return (
            ring.reshape(count, -1)[:, :ring_elements],
            tags.reshape(count, -1)[:, :tag_elements],
        )

    if batch == 8 and count >= 16 and count % 16 == 0 and tokens <= 8:
        if not envs.VLLM_TPU_QSA_RING_DMA_BATCH:
            batch = 16

    def kernel(
        indices, source, ring_out, tags_out, staged, null_staged, semaphores, null_sem
    ):
        first = pl.program_id(0) * batch
        any_null = jnp.bool_(False)
        for lane in range(batch):
            any_null = any_null | (indices[first + lane] <= 0)

        @pl.when(any_null)
        def _start_null():
            pltpu.make_async_copy(
                source.at[0, pl.ds(0, tokens)],
                null_staged.at[0],
                null_sem,
            ).start()

        for lane in range(batch):

            @pl.when(indices[first + lane] > 0)
            def start(*, lane=lane):
                pltpu.make_async_copy(
                    source.at[indices[first + lane], pl.ds(0, tokens)],
                    staged.at[lane],
                    semaphores.at[lane],
                ).start()

        @pl.when(any_null)
        def _wait_null():
            pltpu.make_async_copy(
                source.at[0, pl.ds(0, tokens)],
                null_staged.at[0],
                null_sem,
            ).wait()

        for lane in range(batch):
            active = indices[first + lane] > 0

            @pl.when(active)
            def _load_active(*, lane=lane):
                pltpu.make_async_copy(
                    source.at[indices[first + lane], pl.ds(0, tokens)],
                    staged.at[lane],
                    semaphores.at[lane],
                ).wait()
                ring_out[lane] = typed_ldst.load_typed(
                    staged.at[lane, pl.ds(0, ring_tokens)], view_dtype=jnp.bfloat16
                )
                tags_out[lane] = typed_ldst.load_typed(
                    staged.at[lane, pl.ds(ring_tokens, tag_tokens)],
                    view_dtype=jnp.int32,
                )

            @pl.when(~active)
            def _load_null(*, lane=lane):
                ring_out[lane] = typed_ldst.load_typed(
                    null_staged.at[0, pl.ds(0, ring_tokens)], view_dtype=jnp.bfloat16
                )
                tags_out[lane] = typed_ldst.load_typed(
                    null_staged.at[0, pl.ds(ring_tokens, tag_tokens)],
                    view_dtype=jnp.int32,
                )

    ring, tags = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(count // batch,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[
                pl.BlockSpec((batch, ring_rows, lanes), lambda i, *_: (i, 0, 0)),
                pl.BlockSpec((batch, tag_rows, lanes), lambda i, *_: (i, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((batch, tokens, *payload), pool.dtype),
                pltpu.VMEM((1, tokens, *payload), pool.dtype),
                pltpu.SemaphoreType.DMA((batch,)),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((count, ring_rows, lanes), jnp.bfloat16),
            jax.ShapeDtypeStruct((count, tag_rows, lanes), jnp.int32),
        ],
        name="qwen4_exp_ring_tags_batched_read",
    )(ids, pool)
    return (
        ring.reshape(count, -1)[:, :ring_elements],
        tags.reshape(count, -1)[:, :tag_elements],
    )


def write_ring_and_tags(
    pool: jax.Array, ring: jax.Array, tags: jax.Array, ids: jax.Array
) -> jax.Array:
    """Write unique positive IDs in place, preserving idle/null page bytes."""
    count, ring_elements = ring.shape
    tag_elements = tags.shape[-1]
    ring_tokens, ring_rows = region_rows(pool, ring_elements, ring.dtype)
    tag_tokens, tag_rows = region_rows(pool, tag_elements, tags.dtype)
    tokens = ring_tokens + tag_tokens
    assert tokens <= pool.shape[1]
    payload = tuple(pool.shape[2:])
    lanes = pool.shape[-1]
    batch = get_ring_tag_dma_batch(
        pool, count, ring_elements=ring_elements, tag_elements=tag_elements
    )
    ring = jnp.pad(ring, ((0, 0), (0, ring_rows * lanes - ring_elements))).reshape(
        count, ring_rows, lanes
    )
    tags = jnp.pad(tags, ((0, 0), (0, tag_rows * lanes - tag_elements))).reshape(
        count, tag_rows, lanes
    )

    def kernel(indices, ring_ref, tags_ref, _old, target, staged, semaphores):
        first = pl.program_id(0) * batch
        for lane in range(batch):
            typed_ldst.store_typed(
                staged.at[lane, pl.ds(0, ring_tokens)], ring_ref[lane]
            )
            typed_ldst.store_typed(
                staged.at[lane, pl.ds(ring_tokens, tag_tokens)], tags_ref[lane]
            )

            @pl.when(indices[first + lane] > 0)
            def start(*, lane=lane):
                pltpu.make_async_copy(
                    staged.at[lane],
                    target.at[indices[first + lane], pl.ds(0, tokens)],
                    semaphores.at[lane],
                ).start()

        for lane in range(batch):

            @pl.when(indices[first + lane] > 0)
            def wait(*, lane=lane):
                pltpu.make_async_copy(
                    staged.at[lane],
                    target.at[indices[first + lane], pl.ds(0, tokens)],
                    semaphores.at[lane],
                ).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(count // batch,),
            in_specs=[
                pl.BlockSpec((batch, ring_rows, lanes), lambda i, *_: (i, 0, 0)),
                pl.BlockSpec((batch, tag_rows, lanes), lambda i, *_: (i, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((batch, tokens, *payload), pool.dtype),
                pltpu.SemaphoreType.DMA((batch,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        name="qwen4_exp_ring_tags_batched_write",
    )(ids, ring, tags, pool)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

# Provenance: `write_main_rows` of src/vllm_torchtpu/kernels/qwen4_exp/pooled_qsa.py
#   at 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65; the experimental pooled_qsa copy on
#   this branch does not have it yet.
"""Main-KV row writes for the megakernel's stacked QSA cache writes."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def write_main_rows(pool, rows, page, offsets):
    """``pool.at[page, offsets].set(rows, mode="drop")`` for distinct (page, offset)
    pairs: one row DMA per row with ``page < len(pool)``, all in flight together.
    At decode sizes the XLA scatter costs ~150-175 ns per row (served decode
    capture j-6d33090e: 48 rows in 8.4 us, 96 in 14.3 us).
    """
    if rows.shape[1:] != pool.shape[2:] or rows.dtype != pool.dtype:
        raise ValueError("main KV rows must be whole pool rows")
    count, pages = len(rows), len(pool)

    def kernel(pages_ref, offsets_ref, source_ref, _old_ref, target_ref, semaphore):
        def row_copy(row):
            return pltpu.make_async_copy(
                source_ref.at[pl.ds(row, 1)],
                target_ref.at[pages_ref[row], pl.ds(offsets_ref[row], 1)],
                semaphore,
            )

        def each_written(action):
            def body(row, carry):
                @pl.when(pages_ref[row] < pages)
                def run():
                    action(row)

                return carry

            jax.lax.fori_loop(0, count, body, 0)

        each_written(lambda row: row_copy(row).start())
        each_written(lambda row: row_copy(row).wait())

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[
                pl.BlockSpec(rows.shape, lambda *_: (0,) * rows.ndim),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        name="qwen4_exp_main_kv_row_write",
    )(page.astype(jnp.int32), offsets.astype(jnp.int32), rows, pool)

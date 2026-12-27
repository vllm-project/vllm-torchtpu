# SPDX-License-Identifier: Apache-2.0
"""Row gather that its consumers cannot relayout.

XLA:TPU lowers ``x[idx]`` on a wide 2-D operand (e.g. [tokens, vocab] uniform
noise) by first splitting the WHOLE operand along its minor dim and only then
gathering the rows, so gathering a few rows costs a copy of all of them. Here
each row is copied by its own HBM-to-HBM DMA instead. A copy: the result
equals ``x[idx]`` bit for bit. 32-bit dtypes only: a 16-bit table packs two
rows per sublane, so a single row is not a DMA slice.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows per call: each is its own DMA, unrolled in the kernel.
MAX_ROWS = 128


def is_supported(shape: tuple[int, ...], num: int, itemsize: int) -> bool:
    """Whether `gather_rows` takes `num` rows of a table of this shape."""
    return len(shape) == 2 and 0 < num <= MAX_ROWS and itemsize == 4


def gather_rows(x: jax.Array, idx: jax.Array) -> jax.Array:
    """``x[idx]`` for a 2-D ``x`` and 1-D non-negative ``idx`` (clamped into
    range, as XLA's gather clamps), at the shapes `is_supported` accepts."""
    num = idx.shape[0]
    if idx.ndim != 1 or not is_supported(x.shape, num, jnp.dtype(x.dtype).itemsize):
        raise ValueError(f"gather_rows: unsupported {x.shape} {x.dtype}, {idx.shape}")
    idx = jnp.clip(idx.astype(jnp.int32), 0, x.shape[0] - 1)

    def kernel(idx_ref, x_hbm, out_hbm, sems):
        copies = [
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(idx_ref[i], 1)], out_hbm.at[pl.ds(i, 1)], sems.at[i]
            )
            for i in range(num)
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[pltpu.SemaphoreType.DMA((num,))],
        ),
        out_shape=jax.ShapeDtypeStruct((num, x.shape[1]), x.dtype),
    )(idx, x)

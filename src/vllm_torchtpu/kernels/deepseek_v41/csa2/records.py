# SPDX-License-Identifier: Apache-2.0
"""CSA2 main records of prefill selections: page-table lookup on the TensorCore."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Pages per lane gather: one vector register row of the page table.
_CHUNK = 128
# Rows per grid step, and per vector register of selections.
_BLOCK, _GROUP = 64, 8
# Page chunks per scan iteration.
_STEP = 2
# VMEM for the page table, held whole (and double-buffered by the pipeline).
MAX_TABLE_BYTES = 8 << 20


def _records_kernel(
    chunks_ref, requests_ref, table_ref, selected_ref, out_ref, *, pages, page_size
):
    """Records of one block of rows, scanning the 128-page chunks of the page
    table only up to the block's largest page (``chunks_ref``). A block whose
    rows share one request reads one table row per chunk."""
    block = out_ref.shape[0]
    num_chunks = table_ref.shape[1] // _CHUNK
    shift = page_size.bit_length() - 1
    first_row = pl.program_id(0) * block
    steps = (chunks_ref[pl.program_id(0)] + _STEP - 1) // _STEP
    sublane = jax.lax.broadcasted_iota(jnp.int32, (_GROUP, _CHUNK), 0)

    def table_row(request, chunk):
        """[8, 128]: ``chunk`` of ``request``'s page-table row on every sublane."""
        tile = table_ref[
            pl.ds(pl.multiple_of((request >> 3) << 3, 8), 8),
            pl.ds(pl.multiple_of(chunk * _CHUNK, _CHUNK), _CHUNK),
        ]
        tile = pltpu.roll(tile, (8 - (request & 7)) & 7, 0)
        return jnp.broadcast_to(tile[0:1], (_GROUP, _CHUNK))

    def group_rows(group, chunk):
        row = first_row + group * _GROUP
        window = table_row(requests_ref[row], chunk)
        for i in range(1, _GROUP):
            window = jnp.where(
                sublane == i, table_row(requests_ref[row + i], chunk), window
            )
        return window

    def scan(one_request):
        def step(s, carry):
            for k in range(_STEP):
                chunk = s * _STEP + k
                # Past the last chunk (an odd count) the load repeats it and
                # the compare below takes none of it.
                loaded = jnp.minimum(chunk, num_chunks - 1)
                if one_request:
                    window = table_row(requests_ref[first_row], loaded)
                for group in range(block // _GROUP):
                    sl = pl.ds(group * _GROUP, _GROUP)
                    if not one_request:
                        window = group_rows(group, loaded)
                    page = jnp.minimum(
                        jnp.maximum(selected_ref[sl, :], 0) >> shift, pages - 1
                    )
                    got = jnp.take_along_axis(window, page & (_CHUNK - 1), axis=1)
                    out_ref[sl, :] = jnp.where(
                        page // _CHUNK == chunk, got, out_ref[sl, :]
                    )
            return carry

        jax.lax.fori_loop(0, steps, step, 0)

    out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
    jax.lax.cond(
        requests_ref[first_row] == requests_ref[first_row + block - 1],
        functools.partial(scan, True),
        functools.partial(scan, False),
    )
    for group in range(block // _GROUP):
        sl = pl.ds(group * _GROUP, _GROUP)
        selected = selected_ref[sl, :]
        records = out_ref[sl, :] * page_size + (
            jnp.maximum(selected, 0) & (page_size - 1)
        )
        out_ref[sl, :] = jnp.where(selected >= 0, records, -1)


def supported(physical_pages: jax.Array, page_size: int) -> bool:
    """Whether `lookup_main_records` takes this table: held in VMEM whole."""
    rows = -(-physical_pages.shape[0] // 8) * 8
    columns = -(-physical_pages.shape[1] // _CHUNK) * _CHUNK
    return 2 * rows * columns * 4 <= MAX_TABLE_BYTES and not page_size & (page_size - 1)


def lookup_main_records(
    selected: jax.Array,
    physical_pages: jax.Array,
    requests: jax.Array,
    *,
    page_size: int,
    interpret: bool = False,
) -> jax.Array:
    """``physical_pages[requests, selected // page_size] * page_size +
    selected % page_size`` where ``selected >= 0``, else -1, with page indices
    clipped to the table; ``selected`` [T, W] (W <= 512), ``requests`` [T]
    non-decreasing. Returns [T, 512] int32.

    The page lookup scans 128-page chunks of the table only up to each block's
    largest page, so its cost follows the context rather than the table width.
    """
    if not supported(physical_pages, page_size):
        raise ValueError(f"page table {physical_pages.shape} / page size {page_size}")
    tokens, width = selected.shape
    rows, pages = physical_pages.shape
    block = _BLOCK if tokens % _BLOCK == 0 else _GROUP
    padded = -tokens % block
    selected = jnp.pad(selected, ((0, padded), (0, 512 - width)), constant_values=-1)
    requests = jnp.pad(requests.astype(jnp.int32), (0, padded), mode="edge")
    table = jnp.pad(
        physical_pages.astype(jnp.int32),
        ((0, -rows % 8), (0, -pages % _CHUNK)),
    )
    page = jnp.minimum(jnp.maximum(selected, 0) // page_size, pages - 1)
    chunks = (page.reshape(-1, block * 512).max(axis=1) // _CHUNK + 1).astype(jnp.int32)
    out = pl.pallas_call(
        functools.partial(_records_kernel, pages=pages, page_size=page_size),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec(table.shape, lambda t, *_: (0, 0)),
                pl.BlockSpec((block, 512), lambda t, *_: (t, 0)),
            ],
            out_specs=pl.BlockSpec((block, 512), lambda t, *_: (t, 0)),
            grid=(selected.shape[0] // block,),
        ),
        out_shape=jax.ShapeDtypeStruct(selected.shape, jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True
        ),
        name="csa2_main_records",
        interpret=interpret,
    )(chunks, requests, table, selected)
    return out[:tokens]

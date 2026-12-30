# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SparseCore candidate K gather: every valid block's pages land at its slot."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    gather_candidate_keys,
)

POOL, PAGE, BLOCK = 512, 256, 8


def _whole_pages(ids):
    # The result holds whole pages of IDs; a trailing partial page is dropped.
    flat = ids.reshape(-1)
    return flat[: flat.size // (PAGE_RECORDS // BLOCK) * (PAGE_RECORDS // BLOCK)]


def _expected(bank, ids, layout):
    per_page, source_per_page = PAGE_RECORDS // BLOCK, PAGE // BLOCK
    flat = _whole_pages(ids)
    pool = bank.reshape(-1, BLOCK)
    out = np.zeros((flat.size * PAGE_ROWS, BLOCK), np.int32)
    fields = np.arange(PAGE_ROWS)
    for n in np.flatnonzero(flat >= 0):
        row = flat[n] // source_per_page * layout.page_stride
        source = row * per_page + flat[n] % source_per_page + fields * source_per_page
        out[n // per_page * PAGE_ROWS * per_page + fields * per_page + n % per_page] = (
            pool[source]
        )
    return out


@pytest.mark.parametrize(
    "rows,count,live_rows",
    [
        (16, 4096, 3),  # decode bucket: 96-ID groups straddle the last ID
        (4, 2304, 4),  # IDs tile the 96-ID groups exactly
        (3, 1000, 2),  # rows not a whole number of pages: padded result
    ],
)
def test_candidate_key_gather(rows, count, live_rows):
    if jax.default_backend() != "tpu":
        pytest.skip("The SparseCore gather requires TPU")
    rng = np.random.default_rng(rows * count)
    layout = PackedFP8Layout(POOL, page_size=PAGE)
    bank = rng.integers(-(2**31), 2**31 - 1, (POOL * layout.page_rows, 128), np.int64)
    bank = bank.astype(np.int32)
    ids = np.full((rows, count), -1, np.int32)
    for r in range(live_rows):
        n = count - int(rng.integers(0, count // 4))
        ids[r, :n] = rng.choice(POOL * (PAGE // BLOCK), n, replace=False)
    offsets = np.minimum(np.arange(rows + 1), live_rows).astype(np.int32)

    keys = gather_candidate_keys(
        (jnp.asarray(bank),),
        jnp.asarray(ids),
        jnp.asarray(offsets),
        block=BLOCK,
        layout=layout,
    )

    expected = _expected(bank, ids, layout)
    assert keys.shape == (rows * count // (PAGE_RECORDS // BLOCK) * PAGE_ROWS, 128)
    got = np.asarray(keys).reshape(-1, PAGE_ROWS, PAGE_RECORDS // BLOCK, BLOCK)
    valid = (_whole_pages(ids).reshape(-1, PAGE_RECORDS // BLOCK) >= 0)[
        :, None, :, None
    ]
    want = expected.reshape(got.shape)
    np.testing.assert_array_equal(np.where(valid, got, 0), np.where(valid, want, 0))

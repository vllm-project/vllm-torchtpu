# SPDX-License-Identifier: Apache-2.0
"""CSA2 main records: the bounded page-table scan equals plain indexing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2 import records

PAGE_SIZE = 128


def _expected(selected, table, requests):
    logical = np.maximum(selected, 0)
    page = np.clip(logical // PAGE_SIZE, 0, table.shape[1] - 1)
    out = table[requests[:, None], page] * PAGE_SIZE + logical % PAGE_SIZE
    out = np.where(selected >= 0, out, -1)
    return np.pad(out, ((0, 0), (0, 512 - selected.shape[1])), constant_values=-1)


@pytest.mark.parametrize(
    "tokens, width, rows, pages, longest",
    [
        (256, 512, 64, 4096, 30_000),  # one prefill request, short context
        (256, 512, 64, 4096, 436_000),  # long context: most chunks scanned
        (128, 512, 5, 4096, 524_288),  # every chunk, ids past the table clipped
        (1024, 512, 64, 4096, 61_000),
        (16, 512, 3, 4096, 2_000),  # decode bucket: 8-row blocks
        (40, 256, 9, 1000, 100_000),  # unaligned rows, pages and width
    ],
)
@pytest.mark.parametrize("layout", ["prefill", "mixed", "boundary"])
def test_records_match_indexing(tokens, width, rows, pages, longest, layout):
    rng = np.random.default_rng(tokens + rows + longest)
    table = rng.integers(0, 1 << 20, (rows, pages)).astype(np.int32)
    if layout == "prefill":
        # A few decode rows of one request, then one prefill request.
        requests = np.full(tokens, rows - 1, np.int32)
        requests[: min(6, tokens)] = 0
    elif layout == "boundary":
        # One request boundary inside a block; the other blocks hold one request.
        requests = np.where(np.arange(tokens) < 70 % tokens, 0, rows - 1)
        requests = requests.astype(np.int32)
    else:
        requests = np.sort(rng.integers(0, rows, tokens)).astype(np.int32)
    selected = rng.integers(-1, longest, (tokens, width)).astype(np.int32)
    selected[rng.random((tokens, width)) < 0.1] = -1
    got = records.lookup_main_records(
        jnp.asarray(selected),
        jnp.asarray(table),
        jnp.asarray(requests),
        page_size=PAGE_SIZE,
        interpret=jax.default_backend() != "tpu",
    )
    np.testing.assert_array_equal(np.asarray(got), _expected(selected, table, requests))


def test_supported_gate():
    table = jax.ShapeDtypeStruct((1024, 4096), jnp.int32)
    assert not records.supported(table, PAGE_SIZE)
    assert not records.supported(jax.ShapeDtypeStruct((512, 4096), jnp.int32), 128)
    assert not records.supported(jax.ShapeDtypeStruct((8, 128), jnp.int32), 96)
    assert records.supported(jax.ShapeDtypeStruct((64, 4096), jnp.int32), PAGE_SIZE)

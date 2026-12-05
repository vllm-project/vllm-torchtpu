# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the TensorCore top-k at the DSv4.1 widths.

The contract (``jax.lax.top_k`` over the eligible finite scores, ties to the
lowest column, ascending columns, ``-1`` suffix) is modelled in NumPy.
k = 512 is the indexer selection and k = 2048 the layer-20 candidate blocks.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import topk

from .helpers import interpreting

pytestmark = pytest.mark.cpu_test

N = 16384  # the smallest supported row width


def reference_topk(bits, k, lengths):
    rows, n = bits.shape
    out = np.full((rows, k), -1, np.int32)
    keys = bits ^ ((bits >> 31) & np.int32(0x7FFFFFFF))
    neg_inf = int(np.float32(-np.inf).view(np.int32) ^ np.int32(0x7FFFFFFF))
    for r in range(rows):
        length = int(np.clip(lengths[r], 0, n))
        key = keys[r, :length]
        cols = np.flatnonzero(key > neg_inf)
        order = np.lexsort((cols, -key[cols].astype(np.int64)))
        chosen = np.sort(cols[order[:k]])
        out[r, : chosen.size] = chosen
    return out


def _case(kind, rows, rng):
    lengths = np.full((rows,), N, np.int32)
    if kind == "random":
        x = rng.standard_normal((rows, N)).astype(np.float32)
    elif kind == "verify":
        x = rng.standard_normal((rows, N)).astype(np.float32)
        lengths = (N - 6 + np.arange(rows) % 6).astype(np.int32)
    elif kind == "short":
        x = rng.standard_normal((rows, N)).astype(np.float32)
        lengths = rng.integers(0, 3000, size=rows).astype(np.int32)
        lengths[0] = 0
    elif kind == "ties":
        x = rng.integers(0, 9, size=(rows, N)).astype(np.float32)
    elif kind == "zeros":
        x = np.where(rng.random((rows, N)) < 0.5, -0.0, 0.0).astype(np.float32)
        x[rng.random((rows, N)) < 0.01] = 1.0
    elif kind == "neg_inf":
        x = np.full((rows, N), -np.inf, np.float32)
        live = rng.random((rows, N)) < 0.05
        x[live] = rng.standard_normal(live.sum()).astype(np.float32)
    else:
        raise ValueError(kind)
    return x.view(np.int32), lengths


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "kind", ["random", "verify", "short", "ties", "zeros", "neg_inf"]
)
def test_matches_reference(kind, k):
    bits, lengths = _case(kind, 8, np.random.default_rng(k))
    groups = topk.to_group_layout(jnp.asarray(bits))
    ids, mask = topk.tc_topk_grouped(
        groups, jnp.asarray(lengths), k=k, interpret=interpreting(), with_mask=True
    )
    want = reference_topk(bits, k, lengths)
    np.testing.assert_array_equal(np.asarray(ids), want)
    # The mask marks exactly the selected columns.
    member = np.asarray(topk.from_group_layout(mask, 8)) != 0
    columns = np.arange(N)[None, :]
    member &= columns < lengths[:, None]
    expect = np.zeros_like(member)
    for r in range(8):
        chosen = want[r][want[r] >= 0]
        expect[r, chosen] = True
    np.testing.assert_array_equal(member, expect)


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("kind", ["verify", "ties"])
def test_live_rows_skip_empty_rows(kind, k):
    """A verify group (rows 6, 7 never hold a request): extracting only the
    first 6 rows gives the same ids and values, and -1 for rows 6, 7."""
    bits, lengths = _case(kind, 8, np.random.default_rng(11 + k))
    lengths[6:] = 0
    groups = topk.to_group_layout(jnp.asarray(bits))
    args = (groups, jnp.asarray(lengths))
    kw = dict(k=k, interpret=interpreting(), with_values=True)
    ids, vals = topk.tc_topk_grouped(*args, **kw)
    ids6, vals6 = topk.tc_topk_grouped(*args, live_rows=6, **kw)
    np.testing.assert_array_equal(np.asarray(ids6), np.asarray(ids))
    np.testing.assert_array_equal(np.asarray(ids6), reference_topk(bits, k, lengths))
    live = np.asarray(ids) >= 0
    np.testing.assert_array_equal(np.asarray(vals6)[live], np.asarray(vals)[live])


@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("kind", ["random", "ties", "short", "neg_inf", "wide"])
def test_values_are_the_selected_bits(kind, k):
    rng = np.random.default_rng(7 + k)
    if kind == "wide":  # three 128-segment blocks: slots gathered across blocks
        n = 3 * N
        bits = rng.standard_normal((8, n)).astype(np.float32).view(np.int32)
        lengths = np.array([n, n - 5, 2 * N + 77, N, 9000, n, 0, 40000], np.int32)
    else:
        bits, lengths = _case(kind, 8, rng)
    groups = topk.to_group_layout(jnp.asarray(bits))
    ids, vals = topk.tc_topk_grouped(
        groups, jnp.asarray(lengths), k=k, interpret=interpreting(), with_values=True
    )
    ids, vals = np.asarray(ids), np.asarray(vals)
    np.testing.assert_array_equal(ids, reference_topk(bits, k, lengths))
    live = ids >= 0
    want = np.take_along_axis(bits, np.maximum(ids, 0), axis=1)
    np.testing.assert_array_equal(vals[live], want[live])

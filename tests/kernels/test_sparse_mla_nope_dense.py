# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM-5.3 NoPE sparse MLA: the dead-atom skip and the dense prefill chunks
against the plain sparse path, on TPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import causal_dense
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

pytestmark = pytest.mark.tpu_test

TOPK, KPOOL, LATENT, MAX_SEQS = 2176, 4, 512, 32
# Pages hold 64k keys per sequence whatever the page size.
KEYS_PER_SEQ, TOTAL_KEYS = 8 * 1024, 64 * 1024


def _problem(segments, seed=0, page=1024, heads=8):
    """Rows of `segments` [(q_len, first position)] with GLM-5.3 indexer rows."""
    pages, pps = TOTAL_KEYS // page, KEYS_PER_SEQ // page
    rng = np.random.default_rng(seed)
    positions, cu = [], [0]
    for n, start in segments:
        positions += list(range(start, start + n))
        cu.append(cu[-1] + n)
    cu += [cu[-1]] * (MAX_SEQS + 1 - len(cu))
    topk = np.full((len(positions), TOPK), -1, np.int32)
    for r, p in enumerate(positions):
        visible = (p + 1) // KPOOL
        pools = np.sort(rng.choice(visible, min(512, visible), replace=False))
        row = np.concatenate(
            [(pools[:, None] * KPOOL + np.arange(KPOOL)).reshape(-1)]
            + [np.arange(visible * KPOOL, p + 1)]
        )
        topk[r, : len(row)] = row
    table = np.stack([rng.permutation(pages)[:pps] for _ in range(MAX_SEQS)])
    num_decode = sum(1 for n, _ in segments if n == 1)
    q = rng.standard_normal((len(positions), heads, LATENT)).astype(np.float32)
    # Finite fp8 bytes (no 0x7F/0xFF NaN patterns).
    cache = rng.integers(0, 2**32, (pages, page, 128), dtype=np.uint32)
    cache &= np.uint32(0xBFBFBFBF)
    return (
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(cache),
        jnp.asarray(topk),
        jnp.asarray(table.reshape(-1).astype(np.int32)),
        jnp.asarray(np.array(cu, np.int32)),
        jnp.asarray(np.array([num_decode, len(segments), len(segments)], np.int32)),
    )


def _attend(args, **kwargs):
    return np.asarray(
        sparse_kernel.sparse_ragged_paged_attention(
            *args[:2],
            None,
            *args[2:],
            sm_scale=0.0625,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=256,
            **kwargs,
        ).astype(jnp.float32)
    )


# A lone prefill, 15 decodes then a prefill from position 0 (all-keys rows)
# or from 2600 (selected rows only), and two prefills sharing a chunk.
SEGMENTS = (
    [(1024, 0)],  # every chunk dense: no sparse row at all
    [(1, 3000)] * 15 + [(1009, 0)],
    [(1, 3000)] * 15 + [(1009, 2600)],
    [(1, 3000)] * 15 + [(500, 0), (509, 1700)],
)


@pytest.mark.parametrize("segments", SEGMENTS)
def test_dead_atom_skip_is_exact(segments):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore gather requires a TPU")
    args = _problem(segments)
    np.testing.assert_array_equal(
        _attend(args, skip_dead_gather_atoms=True), _attend(args)
    )


@pytest.mark.parametrize("segments", SEGMENTS)
@pytest.mark.parametrize("max_keys", [0, 8192])
@pytest.mark.parametrize("page,heads", [(1024, 8), (2048, 16)])
def test_dense_chunks_match_sparse(segments, max_keys, page, heads):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore gather requires a TPU")
    args = _problem(segments, page=page, heads=heads)
    want = _attend(args)
    got = _attend(args, causal_dense_rows=True, masked_dense_max_keys=max_keys)
    # Same keys and softmax, summed in another order: bf16-output noise.
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-2 * np.abs(want).max())
    # A fault the comparison must catch: half of one row's keys dropped.
    topk = np.asarray(args[2]).copy()
    row = 600
    live = int((topk[row] >= 0).sum())
    topk[row, live // 2 :] = -1
    bad = _attend(
        (*args[:2], jnp.asarray(topk), *args[3:]),
        causal_dense_rows=True,
        masked_dense_max_keys=max_keys,
    )
    assert np.abs(bad[row] - want[row]).max() > 2e-2 * np.abs(want).max()


def _reference_bitmap(topk, width, num_rows):
    bits = causal_dense.BITMAP_WORD_BITS
    want = np.zeros((num_rows, width // bits), np.uint64)
    for r in range(topk.shape[0]):
        for k in topk[r][(topk[r] >= 0) & (topk[r] < width)]:
            want[r, k // bits] |= np.uint64(1) << np.uint64(k % bits)
    return want.astype(np.uint32).view(np.int32)


@pytest.mark.parametrize("topk_width", [TOPK, TOPK + 16])
def test_selection_bitmap_matches_reference(topk_width):
    """Every selected key's bit, and no other, incl. lanes sharing a word (and
    entries past the last whole block of 4-entry groups)."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore kernel requires a TPU")
    rng = np.random.default_rng(5)
    rows, width = 100, 8192
    topk = np.full((rows, topk_width), -1, np.int32)
    for r in range(rows):
        n = int(rng.integers(0, topk_width + 1))
        # Runs of consecutive keys put many lanes of a vector on one word.
        keys = np.sort(rng.choice(width + 512, n, replace=False))
        topk[r, :n] = keys
    bitmap = np.asarray(
        causal_dense.selection_bitmap(jnp.asarray(topk), width, rows + 28)
    )
    np.testing.assert_array_equal(
        bitmap, _reference_bitmap(topk, width, bitmap.shape[0])
    )


@pytest.mark.parametrize("extra_rows", [28, 200])
def test_selection_bitmap_pooled_rows(extra_rows):
    """Rows of 4-token pools (the indexer's layout), truncated pools and holes;
    with 200 extra rows the output rows past the top-k are zero-filled."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore kernel requires a TPU")
    rng = np.random.default_rng(6)
    rows, width = 100, 8192
    topk = np.full((rows, TOPK), -1, np.int32)
    for r in range(rows):
        pools = np.sort(rng.choice((width + 512) // 4, TOPK // 4 - 1, replace=False))
        keys = (pools[:, None] * 4 + np.arange(4)).reshape(-1)
        n = int(rng.integers(0, keys.size + 1))  # cuts a pool when n % 4
        topk[r, :n] = keys[:n]
        holes = rng.choice(TOPK, int(rng.integers(0, 8)), replace=False)
        topk[r, holes] = -1
    bitmap = np.asarray(
        causal_dense.selection_bitmap(jnp.asarray(topk), width, rows + extra_rows)
    )
    np.testing.assert_array_equal(
        bitmap, _reference_bitmap(topk, width, bitmap.shape[0])
    )

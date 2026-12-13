# SPDX-License-Identifier: Apache-2.0
"""gather_page_ids against a plain-JAX reference.

The kernel walks only the 128-page chunks a token block's logical pages reach;
this checks it still returns page_table[seq, logical] for every top-k entry,
including short contexts in a max-model-len-wide page row, top-k padding (-1)
and token blocks that straddle two sequences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse.kernel import gather_page_ids

# The kernel is a Pallas TPU kernel with no interpret mode, so it runs on a TPU only.
pytestmark = pytest.mark.tpu_test


def _reference(page_indices, seq_page_ids, seq_ids_segment, max_num_seqs):
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    table = page_indices.reshape(max_num_seqs, pages_per_seq)
    logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)
    return table[seq_ids_segment[:, None], logical]


@pytest.mark.parametrize(
    "num_tokens,topk,max_num_seqs,pages_per_seq,ctx_pages",
    [
        (
            4096,
            2048,
            16,
            4096,
            [430, 590, 7, 128, 129, 4096],
        ),  # 1M row, short and full contexts
        (1000, 512, 4, 1024, [1, 300, 1024, 64]),  # tokens not a multiple of the block
        (256, 2048, 2, 4096, [4096, 4096]),  # every chunk reached
    ],
)
def test_gather_page_ids_matches_reference(
    num_tokens, topk, max_num_seqs, pages_per_seq, ctx_pages
):
    rng = np.random.default_rng(0)
    ctx_pages = (ctx_pages * max_num_seqs)[:max_num_seqs]
    page_indices = rng.permutation(max_num_seqs * pages_per_seq).astype(np.int32)
    # Tokens split over the sequences unevenly, so blocks straddle sequence edges.
    cuts = np.sort(
        rng.choice(np.arange(1, num_tokens), max_num_seqs - 1, replace=False)
    )
    seq_ids = np.zeros(num_tokens, np.int32)
    for s, c in enumerate(cuts):
        seq_ids[c:] = s + 1
    seq_page_ids = np.empty((num_tokens, topk), np.int32)
    for t in range(num_tokens):
        n = ctx_pages[seq_ids[t]]
        seq_page_ids[t] = rng.integers(0, n, topk)
    seq_page_ids[rng.random((num_tokens, topk)) < 0.05] = -1  # top-k padding

    args = (jnp.asarray(page_indices), jnp.asarray(seq_page_ids), jnp.asarray(seq_ids))
    got = jax.jit(gather_page_ids, static_argnums=3)(*args, max_num_seqs)
    want = _reference(*args, max_num_seqs)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

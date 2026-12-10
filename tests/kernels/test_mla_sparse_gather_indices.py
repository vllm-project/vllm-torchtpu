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
"""The sparse-MLA top-k -> physical cache row kernel against a numpy lookup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla


def _reference(topk_idx, page_indices, seq_ids, num_seqs, page_size, total_num_pages):
    pages_per_seq = page_indices.size // num_seqs
    table = page_indices.reshape(num_seqs, pages_per_seq)
    logical = np.clip(topk_idx // page_size, 0, pages_per_seq - 1)
    rows = table[seq_ids[:, None], logical] * page_size + topk_idx % page_size
    flat = np.arange(topk_idx.size, dtype=np.int32).reshape(topk_idx.shape)
    page, offset = sparse_mla.scatter_padding_slots(
        jnp.asarray(flat), total_num_pages, page_size
    )
    pad_rows = np.asarray(page) * page_size + np.asarray(offset)
    return np.where(topk_idx == -1, pad_rows, rows)


@pytest.mark.parametrize(
    "lens, pages_per_seq, total_num_pages, block_tokens",
    [
        # Subtiles that straddle requests, a ragged tail, short contexts
        # (empty slots), 16-bit page ids packed in pairs.
        ((100, 3, 120, 33, 0), 300, 22843, 128),
        # Long contexts reach every chunk of the row; several grid steps.
        ((40, 24), 4096, 22843, 32),
        # Page ids past 16 bits: one page per lane.
        ((7, 30, 3), 64, 1 << 17, 128),
    ],
)
def test_gather_physical_rows_matches_lookup(
    lens, pages_per_seq, total_num_pages, block_tokens
):
    rng = np.random.default_rng(0)
    num_seqs, topk, page_size = len(lens), 256, 256
    num_tokens = sum(lens) + 5  # padding tokens past the last request
    page_indices = rng.integers(0, total_num_pages, num_seqs * pages_per_seq)
    page_indices = page_indices.astype(np.int32)
    seq_ids = np.asarray(
        jnp.repeat(
            jnp.arange(num_seqs), jnp.asarray(lens), total_repeat_length=num_tokens
        )
    )
    context = rng.integers(1, pages_per_seq * page_size + 1, num_seqs)
    context[0] = topk // 2  # a short request: half its slots empty
    context = context[seq_ids]
    topk_idx = np.full((num_tokens, topk), -1, np.int32)
    for t, length in enumerate(context):
        if length > topk:
            topk_idx[t] = rng.integers(0, length, topk)
        else:
            topk_idx[t, :length] = rng.permutation(length)

    def run():
        return sparse_mla.gather_physical_rows(
            jnp.asarray(topk_idx),
            jnp.asarray(page_indices),
            jnp.asarray(seq_ids),
            num_seqs,
            page_size=page_size,
            total_num_pages=total_num_pages,
            block_tokens=block_tokens,
        )

    if jax.devices()[0].platform == "tpu":
        got = run()
    else:
        with pltpu.force_tpu_interpret_mode():
            got = run()
    want = _reference(
        topk_idx, page_indices, seq_ids, num_seqs, page_size, total_num_pages
    )
    assert (topk_idx == -1).any()
    np.testing.assert_array_equal(np.asarray(got), want)

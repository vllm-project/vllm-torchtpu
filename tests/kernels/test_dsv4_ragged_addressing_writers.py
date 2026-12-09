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
"""CPU unit tests for shared ragged addressing and `num_seqs` in indexer writers."""

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    kv_cache_utils as streamindex_kv_cache_utils,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import indexer_k_append
from vllm_torchtpu.layers.core.dcp_indexer_cache import scatter_indexer_k_rows


class StreamIndexAndIndexerNumSeqsTest(absltest.TestCase):
    def test_streamindex_get_page_and_slot_ignores_stale_tail_with_num_seqs(self):
        num_tokens = 12
        page_size = 8
        num_pages = 8
        seq_lens = jnp.asarray([5, 5, 8, 8], jnp.int32)
        block_tables = jnp.asarray(
            [
                [0, 1],
                [2, 3],
                [4, 5],
                [6, 7],
            ],
            jnp.int32,
        )
        # Slots 2..3 carry stale offsets from a previous larger batch.
        stale_cu_q_lens = jnp.asarray([0, 5, 10, 11, 12], jnp.int32)
        clean_cu_q_lens = jnp.asarray([0, 5, 10, 10, 10], jnp.int32)

        page, slot = streamindex_kv_cache_utils.get_page_and_slot(
            num_tokens,
            seq_lens,
            block_tables,
            stale_cu_q_lens,
            page_size=page_size,
            num_pages=num_pages,
            num_seqs=jnp.int32(2),
        )
        page_ref, slot_ref = streamindex_kv_cache_utils.get_page_and_slot(
            num_tokens,
            seq_lens,
            block_tables,
            clean_cu_q_lens,
            page_size=page_size,
            num_pages=num_pages,
        )
        np.testing.assert_array_equal(np.asarray(page), np.asarray(page_ref))
        np.testing.assert_array_equal(np.asarray(slot), np.asarray(slot_ref))
        self.assertTrue(
            np.all(np.asarray(page)[10:] == streamindex_kv_cache_utils.OOB_PAGE)
        )

    def test_streamindex_get_dcp_page_and_slot_ignores_stale_tail_with_num_seqs(self):
        num_tokens = 12
        page_size = 8
        num_pages = 4
        dcp_size = 2
        interleave_size = 4
        seq_lens = jnp.asarray([5, 5, 8, 8], jnp.int32)
        block_tables = jnp.asarray(
            [
                [0, 1],
                [2, 3],
                [4, 5],
                [6, 7],
            ],
            jnp.int32,
        )
        stale_cu_q_lens = jnp.asarray([0, 5, 10, 11, 12], jnp.int32)
        clean_cu_q_lens = jnp.asarray([0, 5, 10, 10, 10], jnp.int32)

        for rank in range(dcp_size):
            page, slot = streamindex_kv_cache_utils.get_dcp_page_and_slot(
                num_tokens,
                seq_lens,
                block_tables,
                stale_cu_q_lens,
                jnp.int32(rank),
                page_size=page_size,
                num_pages=num_pages,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                num_seqs=jnp.int32(2),
            )
            page_ref, slot_ref = streamindex_kv_cache_utils.get_dcp_page_and_slot(
                num_tokens,
                seq_lens,
                block_tables,
                clean_cu_q_lens,
                jnp.int32(rank),
                page_size=page_size,
                num_pages=num_pages,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
            )
            np.testing.assert_array_equal(np.asarray(page), np.asarray(page_ref))
            np.testing.assert_array_equal(np.asarray(slot), np.asarray(slot_ref))
            self.assertTrue(
                np.all(np.asarray(page)[10:] == streamindex_kv_cache_utils.OOB_PAGE)
            )

    def test_indexer_k_append_xla_ignores_stale_tail_with_num_seqs(self):
        # Cache shape: [num_pages, block_size_per_kv_packing, kv_packing, lkv_dim]
        cache_init = jnp.zeros((6, 2, 4, 128), dtype=jnp.uint8)
        k_packed = jnp.arange(1, 1 + 12 * 65, dtype=jnp.uint8).reshape(12, 65)
        seq_lens = jnp.asarray([5, 5, 6, 6], jnp.int32)
        page_indices = jnp.asarray([0, 1, 2, 3, 4, 5, 0, 1], jnp.int32)
        stale_cu_q_lens = jnp.asarray([0, 5, 10, 11, 12], jnp.int32)
        clean_cu_q_lens = jnp.asarray([0, 5, 10, 10, 10], jnp.int32)

        actual = indexer_k_append(
            cache_init,
            k_packed,
            seq_lens,
            page_indices,
            stale_cu_q_lens,
            writer="xla",
            kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
            num_seqs=jnp.int32(2),
        )
        expected = indexer_k_append(
            cache_init,
            k_packed,
            seq_lens,
            page_indices,
            clean_cu_q_lens,
            writer="xla",
            kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        )
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        # Pages 4 and 5 belong only to stale slots 2..3 and must stay untouched.
        self.assertTrue(np.all(np.asarray(actual)[4:] == 0))

    def test_scatter_indexer_k_rows_ignores_stale_tail_with_num_seqs(self):
        cache_init = jnp.zeros((4, 2, 4, 128), dtype=jnp.uint8)
        k_packed = jnp.arange(1, 1 + 12 * 65, dtype=jnp.uint8).reshape(12, 65)
        seq_lens = jnp.asarray([5, 5, 6, 6], jnp.int32)
        page_indices = jnp.asarray([0, 1, 2, 3, 0, 1, 2, 3], jnp.int32)
        stale_cu_q_lens = jnp.asarray([0, 5, 10, 11, 12], jnp.int32)
        clean_cu_q_lens = jnp.asarray([0, 5, 10, 10, 10], jnp.int32)

        for rank in range(2):
            actual = scatter_indexer_k_rows(
                cache_init,
                k_packed,
                seq_lens,
                page_indices,
                stale_cu_q_lens,
                jnp.int32(rank),
                cp_size=2,
                interleave_size=4,
                num_seqs=jnp.int32(2),
            )
            expected = scatter_indexer_k_rows(
                cache_init,
                k_packed,
                seq_lens,
                page_indices,
                clean_cu_q_lens,
                jnp.int32(rank),
                cp_size=2,
                interleave_size=4,
            )
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


if __name__ == "__main__":
    absltest.main()

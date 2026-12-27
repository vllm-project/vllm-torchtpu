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
"""Dense-prefix routing of all-selected sparse MLA chunks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout

TOPK = 2048
PAGE = 128
CHUNK = sparse_mla.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE
BATCH = sparse_mla.DEFAULT_ATTENTION_KERNEL_BATCH_SIZE


def _mixed_step(rng, *, num_tokens, num_decode, prefill_start, decode_ctx=8705):
    """`num_decode` one-token decodes, then one prefill chunk from position
    `prefill_start`, as the runner lays out a mixed step."""
    topk = np.full((num_tokens, TOPK), -1, np.int32)
    for t in range(num_decode):
        topk[t] = rng.choice(decode_ctx, TOPK, replace=False)
    for t in range(num_decode, num_tokens):
        pos = prefill_start + t - num_decode
        if pos + 1 <= TOPK:
            topk[t, : pos + 1] = rng.permutation(pos + 1)
        else:
            topk[t] = rng.choice(pos + 1, TOPK, replace=False)
    kv_lens = np.sum(topk != -1, axis=1).astype(np.int32)
    seq_ids = np.minimum(np.arange(num_tokens), num_decode).astype(np.int32)
    return topk, kv_lens, seq_ids


class DensePrefixPlanTest(absltest.TestCase):
    def _plan(self, topk, seq_ids, token_end):
        dense, chunks, meta = sparse_mla._dense_prefix_plan(
            jnp.asarray(np.sum(topk != -1, axis=1, dtype=np.int32)),
            jnp.asarray(seq_ids),
            topk=topk.shape[1],
            token_end=jnp.int32(token_end),
            chunk_size=CHUNK,
            batch_size=BATCH,
        )
        chunks = np.asarray(chunks).reshape(-1, 2)
        np.testing.assert_array_equal(chunks[:, 0], np.asarray(dense))
        return np.asarray(dense), chunks, np.asarray(meta)

    def test_short_prefill_chunks_are_dense(self):
        rng = np.random.default_rng(0)
        topk, _, seq_ids = _mixed_step(
            rng, num_tokens=1024, num_decode=47, prefill_start=977
        )
        dense, chunks, meta = self._plan(topk, seq_ids, token_end=1024)
        # Chunk 0 holds the decodes; a prefill chunk is dense while every
        # row's position is below topk.
        last_pos = 977 + np.arange(1024) - 47
        want = [
            c > 0 and last_pos[c * CHUNK + CHUNK - 1] + 1 <= TOPK for c in range(16)
        ]
        np.testing.assert_array_equal(dense, want)
        rows = np.flatnonzero(want)
        begin, end = rows[0] * CHUNK, (rows[-1] + 1) * CHUNK
        np.testing.assert_array_equal(meta, [begin, end - begin, 1024])
        np.testing.assert_array_equal(chunks[rows, 1], 47)

    def test_a_sparse_chunk_inside_the_range_is_flagged(self):
        rng = np.random.default_rng(4)
        topk, _, seq_ids = _mixed_step(
            rng, num_tokens=1024, num_decode=47, prefill_start=0
        )
        row = 5 * CHUNK + 7  # a full top-k on this row: chunk 5 is sparse
        topk[row] = rng.choice(4096, TOPK, replace=False)
        dense, chunks, meta = self._plan(topk, seq_ids, token_end=1024)
        np.testing.assert_array_equal(dense, [c > 0 and c != 5 for c in range(16)])
        np.testing.assert_array_equal(meta, [CHUNK, 15 * CHUNK, 1024])

    def test_two_short_sequences(self):
        rng = np.random.default_rng(5)
        topk, _, _ = _mixed_step(rng, num_tokens=256, num_decode=0, prefill_start=0)
        # Two short prefills: rows [0, 128) and [128, 256), both from position 0.
        topk[128:] = topk[:128]
        seq_ids = np.repeat(np.arange(2, dtype=np.int32), 128)
        dense, chunks, meta = self._plan(topk, seq_ids, token_end=256)
        np.testing.assert_array_equal(dense, [True] * 4)
        np.testing.assert_array_equal(meta, [0, 256, 256])
        np.testing.assert_array_equal(chunks[:, 1], [0, 0, 1, 1])

    def test_long_prefill_and_decode_only_steps_stay_sparse(self):
        rng = np.random.default_rng(1)
        for start, decodes in ((4096, 47), (0, 1024)):
            topk, _, seq_ids = _mixed_step(
                rng, num_tokens=1024, num_decode=decodes, prefill_start=start
            )
            dense, chunks, meta = self._plan(topk, seq_ids, token_end=1024)
            self.assertFalse(dense.any())
            self.assertEqual(meta[1], 0)

    def test_partial_last_chunk_rounds_to_the_batch(self):
        rng = np.random.default_rng(2)
        topk, _, seq_ids = _mixed_step(
            rng, num_tokens=256, num_decode=0, prefill_start=0
        )
        dense, chunks, meta = self._plan(topk, seq_ids, token_end=150)
        np.testing.assert_array_equal(dense, [True, True, True, False])
        np.testing.assert_array_equal(meta, [0, 160, 150])  # 10 batches of 16


class ChunkSizesTest(absltest.TestCase):
    def test_interior_chunks_between_edge_chunks(self):
        self.assertEqual(
            sparse_mla._chunk_sizes(1024, 64, 128), (64,) + (128,) * 7 + (64,)
        )
        self.assertEqual(sparse_mla._chunk_sizes(256, 64, 128), (64, 128, 64))

    def test_uniform_when_interior_chunks_do_not_apply(self):
        for args in (
            (1024, 64, None),
            (1024, 64, 64),  # not wider
            (1024, 64, 96),  # not a multiple
            (1024, 32, 128),  # 960 interior tokens are not whole chunks
            (128, 64, 128),  # no interior
            (64, 32, 128),
        ):
            num_tokens, chunk, _ = args
            self.assertEqual(
                sparse_mla._chunk_sizes(*args), (chunk,) * (num_tokens // chunk)
            )
        self.assertEqual(sparse_mla._chunk_sizes(16, 64, 128), (16,))


@pytest.mark.tpu_test
class DensePrefixAttentionTest(absltest.TestCase):
    def test_dense_prefix_matches_the_gather_path(self):
        if jax.devices()[0].platform != "tpu":
            self.skipTest("needs a TPU SparseCore")
        rng = np.random.default_rng(3)
        num_tokens, num_decode, heads = 512, 31, 64
        pages, pages_per_seq, max_seqs = 768, 72, 64
        topk, _, _ = _mixed_step(
            rng, num_tokens=num_tokens, num_decode=num_decode, prefill_start=1500
        )
        nope = rng.integers(0, 0x7E, (pages, PAGE, 4, 128), np.uint8)
        rope = rng.integers(0, 0x7E, (pages, PAGE, 64), np.uint8)
        table = np.zeros((max_seqs, pages_per_seq), np.int32)
        table[: num_decode + 1] = rng.integers(
            0, pages, (num_decode + 1, pages_per_seq), np.int32
        )
        cu = np.full((max_seqs + 1,), num_tokens, np.int32)
        cu[: num_decode + 1] = np.arange(num_decode + 1)
        q = rng.standard_normal((num_tokens, heads, 576)).astype(np.float32) * 0.1
        args = (
            jnp.asarray(q[..., :512], jnp.bfloat16),
            jnp.asarray(native_sc_cache_layout.pack_nope(nope)),
            jnp.asarray(native_sc_cache_layout.pack_rope_packed(rope)),
            jnp.asarray(topk),
            jnp.asarray(table.reshape(-1)),
            jnp.asarray(cu),
            jnp.asarray([num_decode, num_decode + 1, num_decode + 1], jnp.int32),
        )
        kwargs = dict(
            sm_scale=0.0625,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.asarray(q[..., 512:], jnp.bfloat16),
        )
        gathered = sparse_mla.sparse_ragged_paged_attention(
            *args, dense_prefix_min_tokens=0, **kwargs
        )
        dense = sparse_mla.sparse_ragged_paged_attention(*args, **kwargs)
        np.testing.assert_allclose(
            np.asarray(dense, np.float32),
            np.asarray(gathered, np.float32),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_interior_chunks_are_bit_exact(self):
        """128-token interior chunks == 64-token chunks, bit for bit, on mixed
        steps whose dense prefix ends inside an interior chunk (that chunk
        attends all its rows; the dense kernel rewrites its dense half), lies
        on a chunk edge, or is absent."""
        if jax.devices()[0].platform != "tpu":
            self.skipTest("needs a TPU SparseCore")
        rng = np.random.default_rng(6)
        num_tokens, num_decode, heads = 1024, 47, 64
        pages, pages_per_seq, max_seqs = 768, 72, 64
        nope = rng.integers(0, 0x7E, (pages, PAGE, 4, 128), np.uint8)
        rope = rng.integers(0, 0x7E, (pages, PAGE, 64), np.uint8)
        table = np.zeros((max_seqs, pages_per_seq), np.int32)
        table[: num_decode + 1] = rng.integers(
            0, pages, (num_decode + 1, pages_per_seq), np.int32
        )
        cu = np.full((max_seqs + 1,), num_tokens, np.int32)
        cu[: num_decode + 1] = np.arange(num_decode + 1)
        q = rng.standard_normal((num_tokens, heads, 576)).astype(np.float32) * 0.1
        # The dense rows end inside the first interior chunk (tokens [64, 192)),
        # at its end, past the last chunk, or there are none.
        for prefill_start in (1954, 1902, 977, 5862):
            topk, _, _ = _mixed_step(
                rng,
                num_tokens=num_tokens,
                num_decode=num_decode,
                prefill_start=prefill_start,
            )
            args = (
                jnp.asarray(q[..., :512], jnp.bfloat16),
                jnp.asarray(native_sc_cache_layout.pack_nope(nope)),
                jnp.asarray(native_sc_cache_layout.pack_rope_packed(rope)),
                jnp.asarray(topk),
                jnp.asarray(table.reshape(-1)),
                jnp.asarray(cu),
                jnp.asarray([num_decode, num_decode + 1, num_decode + 1], jnp.int32),
            )
            kwargs = dict(
                sm_scale=0.0625,
                cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                q_pe=jnp.asarray(q[..., 512:], jnp.bfloat16),
            )
            interior = sparse_mla.sparse_ragged_paged_attention(*args, **kwargs)
            uniform = sparse_mla.sparse_ragged_paged_attention(
                *args, interior_chunk_size=None, **kwargs
            )
            interior, uniform = (np.asarray(x, np.float32) for x in (interior, uniform))
            np.testing.assert_array_equal(interior, uniform, err_msg=f"{prefill_start}")
            # Positive control: the comparison must be able to fail.
            self.assertGreater(np.abs(interior - q[..., :512]).max(), 2e-2)


if __name__ == "__main__":
    absltest.main()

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
"""RPA v3's decode stage against the reference: output and KV cache write-back.

Decode rows walk page-aligned blocks (a sliding-window row starts at the page of
its first key in the window) through a ring of KV buffers. The rows' kv_lens put
windows on both sides of page and block boundaries, and the block sizes cover one
block per row, several blocks and compute chunks per row, and blocks too large
for the prefetch ring (double buffering). With one KV head, rows that fit one
block are computed in pairs (an odd row count leaves a last row alone).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

KV_LENS = [1, 63, 64, 65, 300, 513, 700, 1023, 1500]


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip(f"Requires TPU backend, found {jax.default_backend()!r}.")


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 100, 512])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize(
    "d_block_pages",
    [
        None,  # the default decode blocks
        (2, 1),  # several blocks and compute chunks per row
        (64, 64),  # 4 x 6 MiB buffers at page 64, over VMEM / 4: double buffering
    ],
)
@pytest.mark.parametrize("batched_qo", [True, False])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_decode_stage_matches_reference(
    sliding_window, page_size, d_block_pages, batched_qo, num_kv_heads, monkeypatch
):
    _require_tpu()
    if not batched_qo:  # the per-row query ring
        monkeypatch.setattr(K, "_DECODE_MAX_BATCHED_QO_BYTES", 0)
    # The limit is read at trace time and is not part of jit's cache key.
    jax.clear_caches()
    rng = np.random.default_rng(0)
    dtype = jnp.bfloat16
    num_q_heads, head_dim = 4 * num_kv_heads, 128
    num_seqs = len(KV_LENS)
    pages_per_seq = -(-max(KV_LENS) // page_size)
    total_pages = num_seqs * pages_per_seq + 3
    sm_scale = head_dim**-0.5

    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = jnp.asarray(rng.standard_normal(cache_shape), dtype)
    # Each row gets its own pages, shuffled over the pool.
    page_indices = jnp.asarray(
        rng.permutation(total_pages)[: num_seqs * pages_per_seq], jnp.int32
    )
    q = jnp.asarray(rng.standard_normal((num_seqs, num_q_heads, head_dim)), dtype)
    k = jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype)
    v = jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype)
    kv_lens = jnp.asarray(KV_LENS, jnp.int32)
    cu_q_lens = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.asarray([num_seqs] * 3, jnp.int32)

    kwargs = dict(sm_scale=sm_scale, sliding_window=sliding_window)
    block_kwargs = {}
    if d_block_pages is not None:
        bkv_pages, bkv_c_pages = d_block_pages
        block_kwargs["d_block_sizes"] = (
            1,
            bkv_pages * page_size,
            1,
            bkv_c_pages * page_size,
        )

    args = (q, k, v, cache, kv_lens, page_indices, cu_q_lens, distribution)
    # The kernel donates its inputs: give each call its own copies.
    ref_out, ref_cache = K.ref_ragged_paged_attention(
        *[jnp.copy(a) for a in args], **kwargs
    )
    out, new_cache = K.ragged_paged_attention(
        *[jnp.copy(a) for a in args], **kwargs, **block_kwargs
    )

    np.testing.assert_allclose(
        np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=2e-2
    )
    np.testing.assert_array_equal(
        np.asarray(new_cache, np.float32), np.asarray(ref_cache, np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 512])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_decode_stage_keeps_a_non_finite_kv_in_its_row(sliding_window, num_kv_heads):
    """A NaN in one row's KV must not reach rows whose blocks reuse its buffer."""
    _require_tpu()
    # A long row first, then shorter rows: the KV buffer ring hands row 0's
    # buffer to later rows whose blocks end well before row 0's poisoned token.
    kv_lens = [1500, 63, 300, 64, 65, 1023, 513, 700, 1, 200, 100, 50]
    rng = np.random.default_rng(1)
    dtype = jnp.bfloat16
    num_q_heads, head_dim, page_size = 4 * num_kv_heads, 128, 64
    num_seqs = len(kv_lens)
    pages_per_seq = -(-max(kv_lens) // page_size)
    total_pages = num_seqs * pages_per_seq
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = rng.standard_normal(cache_shape).astype(np.float32)
    page_indices = rng.permutation(total_pages).astype(np.int32)
    # Row 0's second-to-last token: in its window and its KV fetch.
    row, pos = 0, kv_lens[0] - 2
    poisoned = cache.copy()
    poisoned[page_indices[row * pages_per_seq + pos // page_size], pos % page_size] = (
        np.nan
    )

    def run(c):
        out, _ = K.ragged_paged_attention(
            jnp.asarray(rng_q, dtype),
            jnp.asarray(rng_k, dtype),
            jnp.asarray(rng_v, dtype),
            jnp.asarray(c, dtype),
            jnp.asarray(kv_lens, jnp.int32),
            jnp.asarray(page_indices),
            jnp.arange(num_seqs + 1, dtype=jnp.int32),
            jnp.asarray([num_seqs] * 3, jnp.int32),
            sm_scale=head_dim**-0.5,
            sliding_window=sliding_window,
        )
        return np.asarray(out, np.float32)

    rng_q = rng.standard_normal((num_seqs, num_q_heads, head_dim))
    rng_k = rng.standard_normal((num_seqs, num_kv_heads, head_dim))
    rng_v = rng.standard_normal((num_seqs, num_kv_heads, head_dim))
    clean, dirty = run(cache), run(poisoned)
    others = [r for r in range(num_seqs) if r != row]
    np.testing.assert_array_equal(dirty[others], clean[others])
    assert np.isnan(dirty[row]).any()


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 100])
@pytest.mark.parametrize("num_seqs", [8, 9])
@pytest.mark.parametrize("pair_bufs", [4, 6])
def test_decode_row_pairs_are_bit_exact(
    sliding_window, num_seqs, pair_bufs, monkeypatch
):
    """Rows computed in pairs, one or two pairs ahead of their fetch, give the
    outputs and cache of rows computed alone."""
    _require_tpu()
    monkeypatch.setattr(K, "_DECODE_PAIR_NUM_BKV_BUFS", pair_bufs)
    rng = np.random.default_rng(2)
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim, page_size = 4, 1, 128, 64
    kv_lens = rng.integers(1, 1500, num_seqs)
    pages_per_seq = -(-int(kv_lens.max()) // page_size)
    total_pages = num_seqs * pages_per_seq + 3
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    args = (
        jnp.asarray(rng.standard_normal((num_seqs, num_q_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal(cache_shape), dtype),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(
            rng.permutation(total_pages)[: num_seqs * pages_per_seq], jnp.int32
        ),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.asarray([num_seqs] * 3, jnp.int32),
    )

    def run(pairs):
        monkeypatch.setattr(K, "_DECODE_ROW_PAIRS", pairs)
        # The switch is read at trace time and is not part of jit's cache key.
        jax.clear_caches()
        out, cache = K.ragged_paged_attention(
            *[jnp.copy(a) for a in args],
            sm_scale=head_dim**-0.5,
            sliding_window=sliding_window,
        )
        return np.asarray(out, np.float32), np.asarray(cache, np.float32)

    (out_a, cache_a), (out_b, cache_b) = run(True), run(False)
    np.testing.assert_array_equal(out_a, out_b)
    np.testing.assert_array_equal(cache_a, cache_b)


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 100])
@pytest.mark.parametrize("num_seqs", [1, 8, 9])
@pytest.mark.parametrize("pages_per_seq", [128, 256])
@pytest.mark.parametrize("skip_kv_update", [False, True])
def test_decode_page_table_dma_is_bit_exact(
    sliding_window, num_seqs, pages_per_seq, skip_kv_update, monkeypatch
):
    """Copying each row's live page-table entries gives the scalar prefetch's result."""
    _require_tpu()
    rng = np.random.default_rng(3)
    dtype = jnp.bfloat16
    num_q_heads, num_kv_heads, head_dim, page_size = 4, 1, 128, 16
    # Rows of 1 to 130 pages: the copy's 128-entry units, whole and partial, and
    # rows ending on a page boundary (128 pages: one entry past a whole unit).
    kv_lens = rng.integers(1, min(130, pages_per_seq) * page_size, num_seqs)
    kv_lens[0] = 1
    kv_lens[-1] = min(128, pages_per_seq - 1) * page_size
    total_pages = num_seqs * pages_per_seq + 3
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    args = (
        jnp.asarray(rng.standard_normal((num_seqs, num_q_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal((num_seqs, num_kv_heads, head_dim)), dtype),
        jnp.asarray(rng.standard_normal(cache_shape), dtype),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(
            rng.permutation(total_pages)[: num_seqs * pages_per_seq], jnp.int32
        ),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.asarray([num_seqs] * 3, jnp.int32),
    )

    def run(page_table_dma):
        monkeypatch.setattr(K, "_DECODE_PAGE_TABLE_DMA", page_table_dma)
        # The switch is read at trace time and is not part of jit's cache key.
        jax.clear_caches()
        out, cache = K.ragged_paged_attention(
            *[jnp.copy(a) for a in args],
            sm_scale=head_dim**-0.5,
            sliding_window=sliding_window,
            skip_kv_update=skip_kv_update,
        )
        return np.asarray(out, np.float32), np.asarray(cache, np.float32)

    (out_a, cache_a), (out_b, cache_b) = run(True), run(False)
    np.testing.assert_array_equal(out_a, out_b)
    np.testing.assert_array_equal(cache_a, cache_b)


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 100])
@pytest.mark.parametrize("num_seqs", [0, 1, 8, 9, 16])
@pytest.mark.parametrize("d_block_pages", [None, (2, 2)])
@pytest.mark.parametrize(
    "num_q_heads, decode_qkv", [(4, False), (5, False), (4, True), (6, True)]
)
def test_decode_token_major_out_is_bit_exact(
    sliding_window, num_seqs, d_block_pages, num_q_heads, decode_qkv
):
    """The decode stage's token-major output (decode_token_major_out) holds the
    rows of the default output, [tokens, heads * head_dim], with zeros in the
    padding rows, and writes the same cache (an odd head count included), also
    when it reads q, k and v from their fused projection (decode_qkv)."""
    _require_tpu()
    if K.get_tpu_version() < 7:
        pytest.skip("decode_token_major_out runs on v7's batched decode queries.")
    rng = np.random.default_rng(4)
    dtype = jnp.bfloat16
    num_tokens, head_dim, page_size = 16, 128, 64
    kv_lens = np.zeros(num_tokens, np.int32)
    kv_lens[:num_seqs] = rng.integers(1, 1500, num_seqs)
    kv_lens[: min(num_seqs, 1)] = 1  # a row with no cached tokens, only its new one
    if d_block_pages is not None and num_seqs > 1:
        # A row whose new token starts a block (its cached tokens fill the first).
        kv_lens[1] = d_block_pages[0] * page_size + 1
    pages_per_seq = 24
    total_pages = num_tokens * pages_per_seq + 3
    cache_shape = K.get_kv_cache_shape(total_pages, page_size, 1, head_dim, dtype)
    q = jnp.asarray(rng.standard_normal((num_tokens, num_q_heads, head_dim)), dtype)
    k = jnp.asarray(rng.standard_normal((num_tokens, 1, head_dim)), dtype)
    v = jnp.asarray(rng.standard_normal((num_tokens, 1, head_dim)), dtype)
    cache = jnp.asarray(rng.standard_normal(cache_shape), dtype)
    meta = (
        jnp.asarray(kv_lens),
        jnp.asarray(
            rng.permutation(total_pages)[: num_tokens * pages_per_seq], jnp.int32
        ),
        jnp.asarray(np.minimum(np.arange(num_tokens + 1), num_seqs), jnp.int32),
        jnp.asarray([num_seqs] * 3, jnp.int32),
    )
    kwargs = dict(sm_scale=head_dim**-0.5, sliding_window=sliding_window)
    if d_block_pages is not None:  # several blocks per row
        bkv = d_block_pages[0] * page_size
        kwargs["d_block_sizes"] = (1, bkv, 1, d_block_pages[1] * page_size)

    def run(token_major):
        if token_major and decode_qkv:
            qkv = jnp.concatenate(
                [x.reshape(num_tokens, -1) for x in (q, k, v)], axis=1
            )
            return K.ragged_paged_attention(
                qkv,
                None,
                None,
                jnp.copy(cache),
                *meta,
                **kwargs,
                decode_token_major_out=True,
                decode_qkv=True,
            )
        return K.ragged_paged_attention(
            jnp.copy(q),
            jnp.copy(k),
            jnp.copy(v),
            jnp.copy(cache),
            *meta,
            **kwargs,
            decode_token_major_out=token_major,
        )

    (out, new_cache), (tm_out, tm_cache) = run(False), run(True)
    tm_out = np.asarray(tm_out, np.float32)
    assert tm_out.shape == (num_tokens, num_q_heads * head_dim)
    rows = np.asarray(out, np.float32)[:num_seqs]
    np.testing.assert_array_equal(
        tm_out[:num_seqs], rows.reshape(num_seqs, num_q_heads * head_dim)
    )
    np.testing.assert_array_equal(tm_out[num_seqs:], 0)
    np.testing.assert_array_equal(
        np.asarray(tm_cache, np.float32), np.asarray(new_cache, np.float32)
    )

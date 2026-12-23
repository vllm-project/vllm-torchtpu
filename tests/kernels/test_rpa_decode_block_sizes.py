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
"""RPA v3 default decode block sizes.

On v6 the decode compute block stays small even when the fetch block grows to
max-model-len, and the sizes still satisfy the kernel's own checks
(``bkv_sz % bkv_csz == 0``, ``bkv_csz % page_size == 0``). v5 keeps one compute
chunk per fetch block. The TPU test checks chunked decode against the reference
for KV lengths below, at and across compute chunks, with a fetch block of 8192
tokens.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

KV_DTYPES = [jnp.bfloat16, jnp.float8_e4m3fn]


def _decode_sizes(monkeypatch, tpu_version, page_size, pages_per_seq, kv_dtype):
    monkeypatch.setattr(K, "get_tpu_version", lambda: tpu_version)
    return K.get_default_block_sizes(
        jnp.bfloat16,
        kv_dtype,
        16,  # actual_num_q_heads
        2,  # actual_num_kv_heads
        256,  # head_dim
        page_size,
        64,  # max_num_tokens
        64,  # max_num_seqs
        pages_per_seq,
        case=K.RpaCase.DECODE,
    )


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize(
    "page_size, pages_per_seq",
    # 640 and 8208 tokens are page-aligned but not a multiple of the chunk.
    [
        (16, 512),
        (128, 64),
        (256, 32),
        (392, 21),
        (1024, 8),
        (16, 8),
        (128, 5),
        (16, 513),
    ],
)
def test_v6_decode_compute_block_is_small_and_valid(
    monkeypatch, kv_dtype, page_size, pages_per_seq
):
    bs = _decode_sizes(monkeypatch, 6, page_size, pages_per_seq, kv_dtype)
    bkv_sz, bkv_csz = bs["bkv_sz"], bs["bkv_csz"]
    assert bkv_sz % bkv_csz == 0
    assert bkv_csz % page_size == 0
    assert bkv_csz <= max(page_size, K._DECODE_BKV_CSZ)
    # The fetch block still covers up to the whole sequence (and at least one
    # compute chunk).
    assert bkv_csz <= bkv_sz <= pages_per_seq * page_size


@pytest.mark.parametrize(
    "page_size, pages_per_seq, expected_bkv_sz",
    [(128, 5, 512), (16, 513, 8192), (200, 3, 400)],
)
def test_v6_decode_fetch_block_rounds_down_to_whole_chunks(
    monkeypatch, page_size, pages_per_seq, expected_bkv_sz
):
    bs = _decode_sizes(monkeypatch, 6, page_size, pages_per_seq, jnp.float8_e4m3fn)
    assert bs["bkv_sz"] == expected_bkv_sz
    assert bs["bkv_sz"] % bs["bkv_csz"] == 0


def test_v6_decode_fetch_block_stays_large(monkeypatch):
    """Only the compute chunk shrinks: an 8192-token sequence is still fetched
    in one block when VMEM allows it."""
    bs = _decode_sizes(monkeypatch, 6, 16, 512, jnp.float8_e4m3fn)
    assert bs["bkv_sz"] == 8192
    assert bs["bkv_csz"] == K._DECODE_BKV_CSZ


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_v5_decode_keeps_one_chunk_per_fetch_block(monkeypatch, kv_dtype):
    bs = _decode_sizes(monkeypatch, 5, 16, 512, kv_dtype)
    assert bs["bkv_csz"] == bs["bkv_sz"]


@pytest.mark.parametrize(
    "bkv_sz, bkv_csz, cap_tokens, expected",
    [
        # Page size 200: chunk 400, draft cap 1000 -> fetch 800, not 1000.
        (8000, 400, 1000, (800, 400)),
        (8192, 512, 1024, (1024, 512)),
        # Cap below one chunk: the chunk shrinks to the cap.
        (8192, 512, 256, (256, 256)),
        # One chunk per fetch block (v5, v7): unchanged by rounding.
        (8192, 8192, 1024, (1024, 1024)),
    ],
)
def test_cap_kv_block_keeps_fetch_block_a_multiple_of_chunk(
    bkv_sz, bkv_csz, cap_tokens, expected
):
    bs = {"bq_sz": 1, "bkv_sz": bkv_sz, "bq_csz": 1, "bkv_csz": bkv_csz}
    _, bkv, _, csz = K._cap_kv_block(bs, cap_tokens)
    assert (bkv, csz) == expected
    assert bkv % csz == 0


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_chunked_decode_matches_reference_with_long_fetch_block(kv_dtype):
    """Runs the 512-token chunk loop with explicit block sizes, so it covers the
    chunked path on any TPU generation (the default sizes only chunk on v6)."""
    _require_tpu()
    rng = np.random.default_rng(0)
    dtype = jnp.bfloat16
    head_dim, num_kv_heads, num_q_heads = 128, 2, 8
    page_size, pages_per_seq = 16, 512  # max_kv = 8192: one fetch block
    # Below one chunk, exactly one chunk, across chunks, near max_kv.
    kv_lens_list = [37, 512, 1300, 8000]
    num_seqs = len(kv_lens_list)
    total_pages = num_seqs * pages_per_seq

    def r(*shape):
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)

    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, kv_dtype
    )
    cache = np.zeros(cache_shape, np.float32)
    flat = cache.reshape(total_pages * page_size, *cache_shape[2:])
    for i, kv_len in enumerate(kv_lens_list):
        k_hist, v_hist = (
            r(kv_len, num_kv_heads, head_dim),
            r(kv_len, num_kv_heads, head_dim),
        )
        merged = np.asarray(
            K.merge_kv(
                jnp.asarray(k_hist, kv_dtype), jnp.asarray(v_hist, kv_dtype)
            ).astype(jnp.float32)
        )
        start = i * pages_per_seq * page_size
        flat[start : start + kv_len] = merged
    cache = flat.reshape(cache_shape)

    # One decode token per sequence (its K/V is written at position kv_len - 1).
    query = r(num_seqs, num_q_heads, head_dim)
    keys = r(num_seqs, num_kv_heads, head_dim)
    values = r(num_seqs, num_kv_heads, head_dim)
    kv_lens = jnp.asarray(kv_lens_list, jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    cu_q_lens = jnp.arange(num_seqs + 1, dtype=jnp.int32)
    distribution = jnp.asarray([num_seqs, num_seqs, num_seqs], jnp.int32)

    bkv_csz, bkv_sz = K._decode_compute_block(pages_per_seq * page_size, page_size)
    assert (bkv_sz, bkv_csz) == (8192, K._DECODE_BKV_CSZ)

    def run(fn, **kwargs):
        out, _ = fn(
            jnp.asarray(query, dtype),
            jnp.asarray(keys, kv_dtype),
            jnp.asarray(values, kv_dtype),
            jnp.asarray(cache, kv_dtype),
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=head_dim**-0.5,
            **kwargs,
        )
        return np.asarray(out.astype(jnp.float32))

    # The reference casts q and the softmax weights to the KV dtype, so with an
    # fp8 cache it is coarser than the kernel. The tight check is against the
    # kernel computing the whole fetch block as one chunk (the old v6 default).
    ref_atol = 6e-2 if kv_dtype == jnp.float8_e4m3fn else 2e-2
    ref = run(K.ref_ragged_paged_attention)
    one_chunk = run(K.ragged_paged_attention, d_block_sizes=(1, bkv_sz, 1, bkv_sz))
    chunked = run(K.ragged_paged_attention, d_block_sizes=(1, bkv_sz, 1, bkv_csz))
    np.testing.assert_allclose(chunked, one_chunk, atol=1e-2)
    np.testing.assert_allclose(chunked, ref, atol=ref_atol)
    # The default sizes take the same path on v6.
    if K.get_tpu_version() == 6:
        np.testing.assert_allclose(run(K.ragged_paged_attention), chunked, atol=1e-6)


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_chunked_sliding_window_decode_matches_reference(kv_dtype):
    """Sliding-window decode over a fetch block that spans the whole context:
    chunks (and pages) before the window are skipped, so the result must still
    match the reference and the one-chunk kernel for KV lengths below, at and
    far beyond the window."""
    _require_tpu()
    rng = np.random.default_rng(1)
    dtype = jnp.bfloat16
    head_dim, num_kv_heads, num_q_heads = 128, 2, 8
    page_size, pages_per_seq, window = 16, 512, 1024
    kv_lens_list = [37, 1024, 1300, 5000, 8000]
    num_seqs = len(kv_lens_list)
    total_pages = num_seqs * pages_per_seq

    def r(*shape):
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)

    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, kv_dtype
    )
    cache = np.zeros(cache_shape, np.float32)
    flat = cache.reshape(total_pages * page_size, *cache_shape[2:])
    for i, kv_len in enumerate(kv_lens_list):
        merged = np.asarray(
            K.merge_kv(
                jnp.asarray(r(kv_len, num_kv_heads, head_dim), kv_dtype),
                jnp.asarray(r(kv_len, num_kv_heads, head_dim), kv_dtype),
            ).astype(jnp.float32)
        )
        start = i * pages_per_seq * page_size
        flat[start : start + kv_len] = merged
    cache = flat.reshape(cache_shape)

    query = r(num_seqs, num_q_heads, head_dim)
    keys = r(num_seqs, num_kv_heads, head_dim)
    values = r(num_seqs, num_kv_heads, head_dim)

    def make_args():
        # The kernel donates the KV cache buffer, so build fresh inputs per call.
        return (
            jnp.asarray(query, dtype),
            jnp.asarray(keys, kv_dtype),
            jnp.asarray(values, kv_dtype),
            jnp.asarray(cache, kv_dtype),
            jnp.asarray(kv_lens_list, jnp.int32),
            jnp.arange(total_pages, dtype=jnp.int32),
            jnp.arange(num_seqs + 1, dtype=jnp.int32),
            jnp.asarray([num_seqs, num_seqs, num_seqs], jnp.int32),
        )

    bkv_csz, bkv_sz = K._decode_compute_block(pages_per_seq * page_size, page_size)

    def run(fn, **kwargs):
        out, _ = fn(
            *make_args(), sm_scale=head_dim**-0.5, sliding_window=window, **kwargs
        )
        return np.asarray(out.astype(jnp.float32))

    ref_atol = 6e-2 if kv_dtype == jnp.float8_e4m3fn else 2e-2
    ref = run(K.ref_ragged_paged_attention)
    one_chunk = run(K.ragged_paged_attention, d_block_sizes=(1, bkv_sz, 1, bkv_sz))
    chunked = run(K.ragged_paged_attention, d_block_sizes=(1, bkv_sz, 1, bkv_csz))
    np.testing.assert_allclose(chunked, one_chunk, atol=1e-2)
    np.testing.assert_allclose(chunked, ref, atol=ref_atol)


_WINDOW, _PAGE_SIZE, _PAGES_PER_SEQ, _CSZ = 1024, 16, 512, 512
# (q_len, kv_len) per request. The KV before the window of a request's first
# query starts at kv_len - q_len - window + 1: 3072 and 3111 put that exactly
# on the 2048-token fetch block boundary (the whole first fetch block is
# skipped), 900 and 37 are inside the window, and the rest skip part of a
# fetch block.
_SW_DECODE = ((1, 3072), (1, 5000), (1, 8000), (1, 900), (1, 2049), (1, 37))
# Several 64-token query blocks per request, each starting at a later chunk.
# For 4900 and 6700 the window of the last query starts a chunk later than
# that of the first query, so skipping pages by the last query would drop KV
# the first query block reads.
_SW_MIXED = (
    (300, 4900),
    (40, 3111),
    (64, 1500),
    (17, 900),
    (128, 8000),
    (200, 6700),
    (100, 2200),
)


def _sliding_window_run(seqs, case, block_sizes, kv_dtype, *, nan_before_window):
    rng = np.random.default_rng(2)
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    num_seqs = len(seqs)
    max_num_seqs = num_seqs + 2  # with padding rows
    num_tokens = sum(q for q, _ in seqs) + 5  # with padding tokens
    num_pages = max_num_seqs * _PAGES_PER_SEQ + 3
    pages = rng.permutation(num_pages)[: max_num_seqs * _PAGES_PER_SEQ]

    def r(*shape):
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)

    cache_shape = K.get_kv_cache_shape(
        num_pages, _PAGE_SIZE, num_kv_heads, head_dim, kv_dtype
    )
    cache = np.array(
        K.merge_kv(
            jnp.asarray(r(num_pages * _PAGE_SIZE, num_kv_heads, head_dim), kv_dtype),
            jnp.asarray(r(num_pages * _PAGE_SIZE, num_kv_heads, head_dim), kv_dtype),
        ).astype(jnp.float32)
    ).reshape(cache_shape)
    if nan_before_window:
        # The kernel never reads the compute chunks before the window of a
        # request's first query: fill them with NaN, so reading one shows up.
        for i, (q_len, kv_len) in enumerate(seqs):
            unread = max(kv_len - q_len - _WINDOW + 1, 0) // _CSZ * _CSZ
            for p in range(unread // _PAGE_SIZE):
                cache[pages[i * _PAGES_PER_SEQ + p]] = np.nan
    query = r(num_tokens, num_q_heads, head_dim)
    keys = r(num_tokens, num_kv_heads, head_dim)
    values = r(num_tokens, num_kv_heads, head_dim)
    kv_lens = [kv for _, kv in seqs] + [0] * (max_num_seqs - num_seqs)
    cu_q_lens = np.cumsum([0] + [q for q, _ in seqs]).tolist()
    cu_q_lens += [cu_q_lens[-1]] * (max_num_seqs + 1 - len(cu_q_lens))
    distribution = [num_seqs] * 3 if case == "decode" else [0, 0, num_seqs]

    kwargs = {}
    if block_sizes is None:
        fn = K.ref_ragged_paged_attention
    else:
        fn = K.ragged_paged_attention
        _, bkv_sz, _, bkv_csz = block_sizes
        kwargs = dict(
            d_block_sizes=(1, bkv_sz, 1, bkv_csz),
            m_block_sizes=block_sizes,
        )
    out, _ = fn(
        jnp.asarray(query, jnp.bfloat16),
        jnp.asarray(keys, kv_dtype),
        jnp.asarray(values, kv_dtype),
        jnp.asarray(cache, kv_dtype),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(cu_q_lens, jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        sm_scale=head_dim**-0.5,
        sliding_window=_WINDOW,
        **kwargs,
    )
    return np.asarray(out.astype(jnp.float32))[: sum(q for q, _ in seqs)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("bkv_sz", [2048, 8192])
@pytest.mark.parametrize("case", ["decode", "mixed"])
def test_sliding_window_skips_only_unread_kv(case, bkv_sz, kv_dtype):
    """Sliding-window attention with several compute chunks per fetch block,
    for decode and for multi-token rows in several query blocks, with one or
    several fetch blocks per request. The KV before the window of each
    request's first query is NaN: chunked output must equal the output on a
    clean cache bit for bit (no skipped page is read), and match the
    one-chunk kernel and the reference."""
    _require_tpu()
    seqs = _SW_DECODE if case == "decode" else _SW_MIXED
    bq_sz = 1 if case == "decode" else 64
    bq_csz = 1 if case == "decode" else 32
    chunked_sizes = (bq_sz, bkv_sz, bq_csz, _CSZ)
    one_chunk_sizes = (bq_sz, bkv_sz, bq_csz, bkv_sz)

    def run(block_sizes, nan_before_window=False):
        return _sliding_window_run(
            seqs, case, block_sizes, kv_dtype, nan_before_window=nan_before_window
        )

    ref = run(None)
    one_chunk = run(one_chunk_sizes)
    chunked = run(chunked_sizes)
    if case == "decode":
        # Only decode skips the KV before the window; MIXED reads it.
        chunked_nan = run(chunked_sizes, nan_before_window=True)
        assert np.isfinite(chunked_nan).all()
        np.testing.assert_array_equal(chunked_nan, chunked)
    np.testing.assert_allclose(chunked, one_chunk, atol=1e-2)
    # The reference casts q and the softmax weights to the KV dtype; over the
    # ~870k MIXED outputs a few fp8 elements land just past 6e-2.
    ref_atol = 1e-1 if kv_dtype == jnp.float8_e4m3fn else 2e-2
    np.testing.assert_allclose(chunked, ref, atol=ref_atol)

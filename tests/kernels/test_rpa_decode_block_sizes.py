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
from vllm_torchtpu.layers.core.attention_interface import _cap_kv_block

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
    _, bkv, _, csz = _cap_kv_block(bs, cap_tokens)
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

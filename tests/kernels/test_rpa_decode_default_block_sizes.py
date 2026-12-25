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
"""Unit and TPU tests for RPA v3 default decode block sizes."""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

_ATOL_BF16 = 6e-3


@pytest.mark.parametrize("tpu_version", [5, 6, 7])
@pytest.mark.parametrize("kv_dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
def test_decode_default_block_sizes_invariants(tpu_version, kv_dtype):
    """Default decode block sizes satisfy divisibility and alignment invariants."""
    with mock.patch.object(K, "get_tpu_version", return_value=tpu_version):
        for num_kv_heads in (1, 2, 8, 16):
            for page_size in (16, 32, 64, 128, 256, 392, 544, 3072, 8192):
                for pages_per_seq in (1, 8, 32, 48, 64, 128):
                    bs = K.get_default_block_sizes(
                        jnp.bfloat16,
                        kv_dtype,
                        actual_num_q_heads=num_kv_heads * 4,
                        actual_num_kv_heads=num_kv_heads,
                        head_dim=128,
                        page_size=page_size,
                        max_num_tokens=32,
                        max_num_seqs=32,
                        pages_per_seq=pages_per_seq,
                        case=K.RpaCase.DECODE,
                    )

                    bq_sz, bkv_sz, bq_csz, bkv_csz = (
                        bs["bq_sz"],
                        bs["bkv_sz"],
                        bs["bq_csz"],
                        bs["bkv_csz"],
                    )
                    assert bq_sz == 1 and bq_csz == 1
                    assert bkv_csz > 0 and bkv_sz > 0
                    assert bkv_csz <= bkv_sz
                    assert bkv_sz % bkv_csz == 0
                    assert bkv_sz % page_size == 0
                    assert bkv_csz % page_size == 0

                    if tpu_version == 6:
                        assert bkv_csz <= max(page_size, K._V6_DECODE_MAX_BKV_CSZ)
                    else:
                        assert bkv_csz == bkv_sz


@pytest.mark.parametrize(
    "page_size, max_kv, expected_bkv_sz, expected_bkv_csz",
    [
        (128, 2048, 2048, 2048),
        (128, 4096, 4096, 4096),
        (128, 6144, 4096, 4096),
        (128, 8192, 8192, 4096),
        (128, 16384, 16384, 4096),
        (128, 32768, 32768, 4096),
        (256, 16384, 16384, 4096),
        (392, 392 * 100, 31360, 3920),
        (544, 544 * 16, 7616, 3808),
        (8192, 16384, 16384, 8192),
    ],
)
def test_v6_decode_compute_chunk_cap_values(
    page_size, max_kv, expected_bkv_sz, expected_bkv_csz
):
    """TPU v6 decode keeps bkv_sz large while capping bkv_csz at 4096 tokens."""
    with mock.patch.object(K, "get_tpu_version", return_value=6):
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            actual_num_q_heads=4,
            actual_num_kv_heads=1,
            head_dim=128,
            page_size=page_size,
            max_num_tokens=32,
            max_num_seqs=32,
            pages_per_seq=max_kv // page_size,
            case=K.RpaCase.DECODE,
        )
    assert (bs["bkv_sz"], bs["bkv_csz"]) == (expected_bkv_sz, expected_bkv_csz)


@pytest.mark.parametrize("case", [K.RpaCase.PREFILL, K.RpaCase.MIXED])
def test_v6_non_decode_cases_match_v5(case):
    """PREFILL and MIXED defaults remain identical between TPU v5 and v6."""
    kwargs = dict(
        q_dtype=jnp.bfloat16,
        kv_dtype=jnp.bfloat16,
        actual_num_q_heads=4,
        actual_num_kv_heads=1,
        head_dim=128,
        page_size=128,
        max_num_tokens=512,
        max_num_seqs=32,
        pages_per_seq=128,
        case=case,
    )
    with mock.patch.object(K, "get_tpu_version", return_value=5):
        v5 = K.get_default_block_sizes(**kwargs)
    with mock.patch.object(K, "get_tpu_version", return_value=6):
        v6 = K.get_default_block_sizes(**kwargs)
    assert v6 == v5


@pytest.mark.tpu_test
@pytest.mark.parametrize("page_size", [128, 256])
def test_v6_default_chunked_decode_matches_reference(page_size):
    """Default decode block sizes (bkv_sz=16384, bkv_csz=4096 on v6) match ref."""
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU.")

    head_dim, num_kv_heads, num_q_heads = 128, 1, 4
    max_kv = 16384
    pages_per_seq = max_kv // page_size
    kv_lens = (16384, 1, 4095, 4096, 4097, 8192, 12289)
    num_seqs = len(kv_lens)

    if K.get_tpu_version() == 6:
        bs = K.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            num_q_heads,
            num_kv_heads,
            head_dim,
            page_size,
            num_seqs,
            num_seqs,
            pages_per_seq,
            case=K.RpaCase.DECODE,
        )
        assert (bs["bkv_sz"], bs["bkv_csz"]) == (16384, 4096)

    rng = np.random.default_rng(0)
    num_pages = num_seqs * pages_per_seq
    pages = rng.permutation(num_pages).astype(np.int32)

    q = (0.5 * rng.standard_normal((num_seqs, num_q_heads, head_dim))).astype(
        np.float32
    )
    ignored = -64 * q.reshape(num_seqs, num_kv_heads, -1, head_dim).mean(axis=2)
    new_k = np.empty((num_seqs, num_kv_heads, head_dim), np.float32)
    new_v = np.empty_like(new_k)
    cache_shape = K.get_kv_cache_shape(
        num_pages, page_size, num_kv_heads, head_dim, jnp.bfloat16
    )
    cache = (0.25 * rng.standard_normal(cache_shape)).astype(np.float32)
    rows = cache.reshape(num_pages * page_size, *cache_shape[2:])

    chunk = K._V6_DECODE_MAX_BKV_CSZ
    for i, kv_len in enumerate(kv_lens):
        k = np.tile(ignored[i], (kv_len, 1, 1))
        v = 0.25 * (0.5 * rng.standard_normal((kv_len, num_kv_heads, head_dim))).astype(
            np.float32
        )
        pos = np.arange(kv_len)
        in_chunk = pos % chunk
        attended = np.flatnonzero(
            (in_chunk == 0) | (in_chunk == chunk - 1) | (pos >= kv_len - 2)
        )
        k[attended] = (
            0.5 * rng.standard_normal((len(attended), num_kv_heads, head_dim))
        ).astype(np.float32)
        new_k[i], new_v[i] = k[-1], v[-1]
        cached = np.arange(kv_len - 1)
        seq_pages = pages[i * pages_per_seq :][cached // page_size]
        rows[seq_pages * page_size + cached % page_size] = K.merge_kv(
            jnp.asarray(k[:-1], jnp.bfloat16), jnp.asarray(v[:-1], jnp.bfloat16)
        ).astype(jnp.float32)

    args = (
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(new_k, jnp.bfloat16),
        jnp.asarray(new_v, jnp.bfloat16),
        jnp.asarray(cache, jnp.bfloat16),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(pages, jnp.int32),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.full((3,), num_seqs, jnp.int32),
    )
    want, _ = K.ref_ragged_paged_attention(*args, sm_scale=head_dim**-0.5)
    got, _ = K.ragged_paged_attention(
        args[0].copy(),
        args[1].copy(),
        args[2].copy(),
        args[3].copy(),
        *args[4:],
        sm_scale=head_dim**-0.5,
    )
    np.testing.assert_allclose(
        np.asarray(got.astype(jnp.float32)),
        np.asarray(want.astype(jnp.float32)),
        atol=_ATOL_BF16,
        rtol=0,
    )

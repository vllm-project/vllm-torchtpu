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
"""RPA v3 default decode block sizes on v5/v6.

The decode compute block must stay small even when the fetch block grows to
max-model-len, and the sizes must still satisfy the kernel's own checks
(``bkv_sz % bkv_csz == 0``, ``bkv_csz % page_size == 0``). The TPU test checks
the default decode path against the reference for KV lengths below, at and
across compute chunks, with a fetch block of 8192 tokens.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _decode_sizes(monkeypatch, tpu_version, page_size, pages_per_seq):
    monkeypatch.setattr(K, "get_tpu_version", lambda: tpu_version)
    return K.get_default_block_sizes(
        jnp.bfloat16,
        jnp.float8_e4m3fn,
        16,  # actual_num_q_heads
        2,  # actual_num_kv_heads
        256,  # head_dim
        page_size,
        64,  # max_num_tokens
        64,  # max_num_seqs
        pages_per_seq,
        case=K.RpaCase.DECODE,
    )


@pytest.mark.parametrize("tpu_version", [5, 6])
@pytest.mark.parametrize(
    "page_size, pages_per_seq",
    [(16, 512), (128, 64), (256, 32), (392, 21), (1024, 8), (16, 8)],
)
def test_decode_compute_block_is_small_and_valid(
    monkeypatch, tpu_version, page_size, pages_per_seq
):
    bs = _decode_sizes(monkeypatch, tpu_version, page_size, pages_per_seq)
    bkv_sz, bkv_csz = bs["bkv_sz"], bs["bkv_csz"]
    assert bkv_sz % bkv_csz == 0
    assert bkv_csz % page_size == 0
    assert bkv_csz <= max(page_size, K._DECODE_BKV_CSZ)
    # The fetch block still covers up to the whole sequence (and at least one
    # compute chunk).
    assert bkv_csz <= bkv_sz <= K.align_to(pages_per_seq * page_size, page_size)


def test_decode_fetch_block_stays_large(monkeypatch):
    """Only the compute chunk shrinks: an 8192-token sequence is still fetched
    in one block when VMEM allows it."""
    bs = _decode_sizes(monkeypatch, 6, 16, 512)
    assert bs["bkv_sz"] == 8192
    assert bs["bkv_csz"] == K._DECODE_BKV_CSZ


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


@pytest.mark.tpu_test
def test_default_decode_matches_reference_with_long_fetch_block():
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
        total_pages, page_size, num_kv_heads, head_dim, dtype
    )
    cache = np.zeros(cache_shape, np.float32)
    flat = cache.reshape(total_pages * page_size, *cache_shape[2:])
    for i, kv_len in enumerate(kv_lens_list):
        k_hist, v_hist = r(kv_len, num_kv_heads, head_dim), r(
            kv_len, num_kv_heads, head_dim
        )
        merged = np.asarray(
            K.merge_kv(jnp.asarray(k_hist, dtype), jnp.asarray(v_hist, dtype)).astype(
                jnp.float32
            )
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

    def run(fn):
        out, _ = fn(
            jnp.asarray(query, dtype),
            jnp.asarray(keys, dtype),
            jnp.asarray(values, dtype),
            jnp.asarray(cache, dtype),
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=head_dim**-0.5,
        )
        return np.asarray(out.astype(jnp.float32))

    np.testing.assert_allclose(
        run(K.ragged_paged_attention), run(K.ref_ragged_paged_attention), atol=1e-2
    )

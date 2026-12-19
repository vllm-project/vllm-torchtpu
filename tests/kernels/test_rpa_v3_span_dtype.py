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
"""CPU and TPU regression tests for RPA v3 span dtype selection and SWA masking."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    _select_span_int_dtype,
    get_kv_cache_shape,
    merge_kv,
    ragged_paged_attention,
    ref_ragged_paged_attention,
)


@pytest.mark.parametrize(
    (
        "q_dtype",
        "max_kv_len",
        "sliding_window",
        "bkv_csz",
        "tpu_version",
        "expected",
    ),
    [
        # sliding_window=32768 at max_kv_len=8192 wraps 32768 -> -32768 in int16.
        (jnp.bfloat16, 8192, 32768, 256, 7, jnp.int32),
        # Partial sum overflow: align_to(24576, 256) - 1 + 16384 = 40959 > 32767.
        (jnp.bfloat16, 24576, 16384, 256, 7, jnp.int32),
        # Exact int16 boundary on effective_kv_len: 32767 fits, 32768 wraps.
        (jnp.bfloat16, 32767, None, 256, 7, jnp.int16),
        (jnp.bfloat16, 32768, None, 256, 7, jnp.int32),
        # Default DECODE with bkv_csz == max_kv_len=16384 stays on fast int16.
        (jnp.bfloat16, 16384, None, 16384, 7, jnp.int16),
        # Exact int16 boundary with SWA: 32000 - 1 + 768 = 32767 vs + 769 = 32768.
        (jnp.bfloat16, 32000, 768, 256, 7, jnp.int16),
        (jnp.bfloat16, 32000, 769, 256, 7, jnp.int32),
        # Non-aligned max_kv_len: align_to(32001, 256) - 1 = 32255; +512 vs +513.
        (jnp.bfloat16, 32001, 512, 256, 7, jnp.int16),
        (jnp.bfloat16, 32001, 513, 256, 7, jnp.int32),
        # Full attention and small sliding window stay on fast int16.
        (jnp.bfloat16, 8192, None, 256, 7, jnp.int16),
        (jnp.bfloat16, 8192, 512, 256, 7, jnp.int16),
        # TPU version boundary: v5 stays int32, v6 enables int16.
        (jnp.bfloat16, 8192, None, 256, 5, jnp.int32),
        (jnp.bfloat16, 8192, None, 256, 6, jnp.int16),
        # Packed 8-bit query dtype uses int16; unpacked float32 stays int32.
        (jnp.float8_e4m3fn, 8192, 512, 256, 7, jnp.int16),
        (jnp.float32, 8192, None, 256, 7, jnp.int32),
    ],
)
def test_select_span_int_dtype_prevents_int16_overflow(
    q_dtype, max_kv_len, sliding_window, bkv_csz, tpu_version, expected
):
    """RPA v3 on TPU v6+ selects int32 whenever effective_kv_len or
    k_span + sliding_window can exceed int16.max (32767)."""
    got = _select_span_int_dtype(
        q_dtype,
        max_kv_len,
        sliding_window,
        bkv_csz,
        tpu_version=tpu_version,
    )
    assert got == expected


@pytest.mark.parametrize("use_causal_mask", [False, True])
@pytest.mark.parametrize(("q_len", "kv_len"), [(4, 4), (4, 20)])
def test_ref_ragged_paged_attention_sliding_window(use_causal_mask, q_len, kv_len):
    """CPU ref_ragged_paged_attention applies sliding_window for both causal
    and non-causal masks, including multi-page sequences with kv_len > q_len."""
    num_q_heads = 2
    num_kv_heads = 1
    head_dim = 128
    page_size = 16
    pages_per_seq = 2
    dtype = jnp.float32
    sliding_window = 3

    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    queries = jax.random.normal(k1, (q_len, num_q_heads, head_dim), dtype=dtype)
    keys = jax.random.normal(k2, (q_len, num_kv_heads, head_dim), dtype=dtype)
    values = jax.random.normal(k3, (q_len, num_kv_heads, head_dim), dtype=dtype)

    prefix_len = kv_len - q_len
    cache_shape = get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, dtype
    )
    kv_cache = jnp.zeros(cache_shape, dtype=dtype)
    if prefix_len > 0:
        prefix_k = jax.random.normal(
            k4, (prefix_len, num_kv_heads, head_dim), dtype=dtype
        )
        prefix_v = jax.random.normal(
            k5, (prefix_len, num_kv_heads, head_dim), dtype=dtype
        )
        merged_prefix = merge_kv(prefix_k, prefix_v)
        # Write prefix_len tokens starting at page 0, slot 0.
        kv_cache = kv_cache.at[0, :prefix_len].set(merged_prefix[:page_size])
        full_k = jnp.concatenate([prefix_k, keys], axis=0)
        full_v = jnp.concatenate([prefix_v, values], axis=0)
    else:
        full_k = keys
        full_v = values

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    page_indices = jnp.array([0, 1], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    out_swa, _ = ref_ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        sliding_window=sliding_window,
        sm_scale=1.0,
    )
    out_full, _ = ref_ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        sliding_window=None,
        sm_scale=1.0,
    )

    # Independent reference: q_idx in [kv_len - q_len, kv_len), k_idx in [0, kv_len).
    k_rep = jnp.repeat(full_k, num_q_heads // num_kv_heads, axis=1)
    v_rep = jnp.repeat(full_v, num_q_heads // num_kv_heads, axis=1)
    scores = jnp.einsum("qhd,khd->hqk", queries, k_rep)
    q_idx = (kv_len - q_len) + jnp.arange(q_len)[None, :, None]
    k_idx = jnp.arange(kv_len)[None, None, :]
    mask = q_idx < k_idx + sliding_window
    if use_causal_mask:
        mask = jnp.logical_and(mask, q_idx >= k_idx)
    scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
    expected = jnp.einsum("hqk,khd->qhd", jax.nn.softmax(scores, axis=-1), v_rep)

    np.testing.assert_allclose(np.asarray(out_swa), np.asarray(expected), atol=1e-5)
    # Last query at position kv_len - 1 masks out position 0 (kv_len - 1 >= 3).
    assert not np.allclose(np.asarray(out_swa[-1]), np.asarray(out_full[-1]), atol=1e-4)


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [8, 32768])
@pytest.mark.parametrize("use_causal_mask", [True, False])
def test_rpa_v3_sliding_window_tpu_parity(sliding_window, use_causal_mask):
    """Pallas RPA v3 on TPU matches JAX reference for both small sliding windows
    (fast int16 path) and sliding_window=32768 (which overflows int16 if unguarded)."""
    q_len = 16
    kv_len = 32
    prefix_len = kv_len - q_len
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 128
    page_size = 16
    pages_per_seq = 2
    dtype = jnp.bfloat16
    sm_scale = head_dim**-0.5

    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    queries = jax.random.normal(k1, (q_len, num_q_heads, head_dim), dtype=dtype)
    keys = jax.random.normal(k2, (q_len, num_kv_heads, head_dim), dtype=dtype)
    values = jax.random.normal(k3, (q_len, num_kv_heads, head_dim), dtype=dtype)
    prefix_k = jax.random.normal(k4, (prefix_len, num_kv_heads, head_dim), dtype=dtype)
    prefix_v = jax.random.normal(k5, (prefix_len, num_kv_heads, head_dim), dtype=dtype)

    cache_shape = get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, dtype
    )
    kv_cache = jnp.zeros(cache_shape, dtype=dtype)
    kv_cache = kv_cache.at[0, :prefix_len].set(merge_kv(prefix_k, prefix_v))

    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    page_indices = jnp.array([0, 1], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    # Run JAX reference first because ragged_paged_attention donates input buffers.
    out_ref, kv_ref = ref_ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
    )
    out_tpu, kv_tpu = ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
    )

    out_tpu_np = np.asarray(out_tpu, dtype=np.float32)
    out_ref_np = np.asarray(out_ref, dtype=np.float32)
    assert np.all(np.isfinite(out_tpu_np))
    np.testing.assert_allclose(out_tpu_np, out_ref_np, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(
        np.asarray(kv_tpu, dtype=np.float32),
        np.asarray(kv_ref, dtype=np.float32),
        atol=0.0,
        rtol=0.0,
    )

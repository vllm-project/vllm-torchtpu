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
"""Regression tests for RPA v3 sliding-window pre-window NaN masking.

In sliding-window attention layers (for example FP8 KV caches with freed or
null-mapped pages prior to the active window), KV slots strictly before the
current query tile's sliding window can contain NaN bytes. Masking attention
scores alone yields p = 0.0 on those columns, which still produces NaN in the
subsequent P @ V matmul (0.0 * NaN = NaN) unless the corresponding V rows are
also zeroed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


def _build_paged_cache(
    keys: jax.Array,
    values: jax.Array,
    total_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: jnp.dtype,
) -> jax.Array:
    """Packs keys/values for positions [0, kv_len) into a paged RPA v3 cache."""
    cache_shape = K.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, kv_dtype
    )
    merged = K.merge_kv(keys.astype(kv_dtype), values.astype(kv_dtype))
    flat_cache = jnp.zeros((total_pages * page_size, *cache_shape[2:]), dtype=kv_dtype)
    flat_cache = flat_cache.at[: keys.shape[0]].set(merged)
    return flat_cache.reshape(cache_shape)


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize("use_causal_mask", [True, False])
@pytest.mark.parametrize(
    "q_len, distribution",
    [
        (1, (1, 1, 1)),  # decode
        (16, (0, 0, 1)),  # mixed
    ],
)
def test_rpa_v3_sliding_window_ignores_pre_window_nans(
    kv_dtype, use_causal_mask, q_len, distribution
):
    """Pre-window NaN entries in the KV cache must not poison RPA v3 outputs."""
    _require_tpu()
    rng = np.random.default_rng(42)
    q_dtype = jnp.bfloat16
    head_dim = 128
    num_kv_heads = 2
    num_q_heads = 4
    page_size = 16
    total_pages = 24
    kv_len = 320
    sliding_window = 128
    sm_scale = head_dim**-0.5

    # Choose bkv_sz=128 and bkv_csz=128 (satisfying Mosaic TPU's 128-lane minor
    # tiling) so start_bkv_idx = max(processed_q_len - 128, 0) // 128 equals 1
    # (covering KV positions [128, 256)), which spans both pre-window positions
    # (<= kv_len - q_len - sliding_window) and live window positions.
    d_block_sizes = (1, 128, 1, 128)
    m_block_sizes = (16, 128, 16, 128)

    q_np = (rng.standard_normal((q_len, num_q_heads, head_dim)) * 0.5).astype(
        np.float32
    )
    k_hist_np = (rng.standard_normal((kv_len, num_kv_heads, head_dim)) * 0.5).astype(
        np.float32
    )
    v_hist_np = (rng.standard_normal((kv_len, num_kv_heads, head_dim)) * 0.5).astype(
        np.float32
    )

    q = jnp.asarray(q_np, q_dtype)
    k_cur = jnp.asarray(k_hist_np[kv_len - q_len :], kv_dtype)
    v_cur = jnp.asarray(v_hist_np[kv_len - q_len :], kv_dtype)

    clean_cache = _build_paged_cache(
        jnp.asarray(k_hist_np, kv_dtype),
        jnp.asarray(v_hist_np, kv_dtype),
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        kv_dtype,
    )

    # Poison every K/V position strictly prior to the earliest query's window
    # (q_min = kv_len - q_len, so k <= q_min - sliding_window is strictly
    # outside the window for all queries in the tile).
    pre_window_end = kv_len - q_len - sliding_window + 1
    assert pre_window_end > 128, "Test geometry must place NaNs inside fetched block"
    k_poison_np = k_hist_np.copy()
    v_poison_np = v_hist_np.copy()
    k_poison_np[:pre_window_end] = np.nan
    v_poison_np[:pre_window_end] = np.nan

    poisoned_cache = _build_paged_cache(
        jnp.asarray(k_poison_np, kv_dtype),
        jnp.asarray(v_poison_np, kv_dtype),
        total_pages,
        page_size,
        num_kv_heads,
        head_dim,
        kv_dtype,
    )

    kv_lens = jnp.array([kv_len], jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len], jnp.int32)
    dist_arr = jnp.asarray(distribution, jnp.int32)
    scale = 0.5 if kv_dtype == jnp.float8_e4m3fn else None

    kwargs = dict(
        use_causal_mask=use_causal_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        k_scale=scale,
        v_scale=scale,
        d_block_sizes=d_block_sizes,
        m_block_sizes=m_block_sizes,
    )

    expected_out, _ = K.ragged_paged_attention(
        q.copy(),
        k_cur.copy(),
        v_cur.copy(),
        clean_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
        **kwargs,
    )
    actual_out, _ = K.ragged_paged_attention(
        q.copy(),
        k_cur.copy(),
        v_cur.copy(),
        poisoned_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
        **kwargs,
    )

    expected_np = np.asarray(expected_out, np.float32)
    actual_np = np.asarray(actual_out, np.float32)
    assert np.all(np.isfinite(actual_np)), "Pre-window NaNs propagated into output"
    np.testing.assert_allclose(actual_np, expected_np, rtol=1e-3, atol=1e-3)

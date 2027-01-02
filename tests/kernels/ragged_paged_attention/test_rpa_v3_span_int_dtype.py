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
"""Regression tests for RPA v3 int16 span overflow (sliding_window & bkv_csz)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    _select_span_int_dtype,
)


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip(f"Requires TPU backend, found {jax.default_backend()!r}.")


@pytest.mark.parametrize(
    ("max_kv_len", "sliding_window", "bkv_csz", "expected"),
    [
        # Global attention (no sliding window): int16 safe up to 32767 when aligned.
        (32767, None, 1, jnp.int16),
        (32768, None, 1, jnp.int32),
        # Last-tile alignment overflow: align_to(30720, 16640) - 1 = 33279 > 32767.
        (30720, None, 16640, jnp.int32),
        (30720, None, 512, jnp.int16),
        # Sliding window: align_to(max_kv_len, bkv_csz) - 1 + sliding_window <= 32767.
        (32256, 512, 512, jnp.int16),  # 32256 - 1 + 512 = 32767
        (32257, 512, 512, jnp.int32),  # align_to(32257, 512) - 1 + 512 = 33279
        # Gemma 4 SWA case (kv_len=32500, max_kv_len=32512, sw=512): int16 wraps.
        (32512, 512, 512, jnp.int32),
        (32000, 1024, 512, jnp.int32),
        (16384, 1024, 512, jnp.int16),
    ],
)
def test_select_span_int_dtype_guards_int16_overflow(
    max_kv_len: int,
    sliding_window: int | None,
    bkv_csz: int,
    expected: jax.typing.DTypeLike,
) -> None:
    got = _select_span_int_dtype(
        jnp.bfloat16, max_kv_len, sliding_window, bkv_csz, tpu_version=7
    )
    assert got == expected


def test_select_span_int_dtype_falls_back_on_fp32_and_pre_v6() -> None:
    assert (
        _select_span_int_dtype(jnp.float32, 1024, 512, 512, tpu_version=7) == jnp.int32
    )
    assert (
        _select_span_int_dtype(jnp.bfloat16, 1024, 512, 512, tpu_version=5) == jnp.int32
    )


@pytest.mark.tpu_test
def test_rpa_v3_sliding_window_near_32k_matches_reference() -> None:
    """Runs RPA v3 at kv_len=32500, sliding_window=512 where int16 wraps."""
    _require_tpu()

    kv_len = 32500
    sliding_window = 512
    page_size = 128
    pages_per_seq = -(-kv_len // page_size)  # 254 -> max_kv_len = 32512
    num_q_heads, num_kv_heads, head_dim = 2, 1, 128
    dtype = jnp.bfloat16
    sm_scale = head_dim**-0.5

    rng = np.random.default_rng(0)
    q = jnp.asarray(
        rng.standard_normal((1, num_q_heads, head_dim), dtype=np.float32), dtype
    )
    all_k = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )
    all_v = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )

    cache_shape = rpa_v3.get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, dtype
    )
    merged = rpa_v3.merge_kv(all_k[:-1], all_v[:-1])
    kv_cache = jnp.zeros(cache_shape, dtype)
    flat_cache = kv_cache.reshape(pages_per_seq * page_size, *cache_shape[2:])
    flat_cache = flat_cache.at[: kv_len - 1].set(merged)
    kv_cache = flat_cache.reshape(cache_shape)

    k_new = all_k[-1:]
    v_new = all_v[-1:]
    kv_lens = jnp.asarray([kv_len], jnp.int32)
    page_indices = jnp.arange(pages_per_seq, dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 1], jnp.int32)
    distribution = jnp.asarray([1, 1, 1], jnp.int32)

    # Snapshot reference inputs before calling ragged_paged_attention, which
    # donates queries/keys/values/kv_cache on TPU.
    q_f32 = np.asarray(q[0], np.float32)  # [num_q_heads, head_dim]
    k_win = np.asarray(all_k[kv_len - sliding_window :, 0], np.float32)  # [W, D]
    v_win = np.asarray(all_v[kv_len - sliding_window :, 0], np.float32)  # [W, D]

    out, _ = rpa_v3.ragged_paged_attention(
        q,
        k_new,
        v_new,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        d_block_sizes=(1, 512, 1, 512),
    )

    # Independent float32 reference over the active sliding window
    # [kv_len - sliding_window, kv_len).
    logits = (q_f32 @ k_win.T) * sm_scale
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    want = probs @ v_win

    got = np.asarray(out[0], np.float32)
    rel_err = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    assert rel_err < 2e-2, f"rel_err={rel_err:.4e} (sliding-window int16 wraparound?)"


@pytest.mark.tpu_test
def test_rpa_v3_bkv_csz_last_tile_near_32k_matches_reference() -> None:
    """Runs RPA v3 at max_kv_len=32000, bkv_csz=3072 (align_to=33792 > int16.max)."""
    _require_tpu()

    kv_len = 31900
    page_size = 128
    pages_per_seq = 250  # max_kv_len = 32000 <= 32767, align_to(32000, 3072) = 33792
    num_q_heads, num_kv_heads, head_dim = 2, 1, 128
    dtype = jnp.bfloat16
    sm_scale = head_dim**-0.5

    rng = np.random.default_rng(1)
    q = jnp.asarray(
        rng.standard_normal((1, num_q_heads, head_dim), dtype=np.float32), dtype
    )
    all_k = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )
    all_v = jnp.asarray(
        rng.standard_normal((kv_len, num_kv_heads, head_dim), dtype=np.float32), dtype
    )

    cache_shape = rpa_v3.get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, dtype
    )
    merged = rpa_v3.merge_kv(all_k[:-1], all_v[:-1])
    kv_cache = jnp.full(cache_shape, 10.0, dtype)  # poison unused tail slots
    flat_cache = kv_cache.reshape(pages_per_seq * page_size, *cache_shape[2:])
    flat_cache = flat_cache.at[: kv_len - 1].set(merged)
    kv_cache = flat_cache.reshape(cache_shape)

    q_f32 = np.asarray(q[0], np.float32)
    k_f32 = np.asarray(all_k[:, 0], np.float32)
    v_f32 = np.asarray(all_v[:, 0], np.float32)

    out, _ = rpa_v3.ragged_paged_attention(
        q,
        all_k[-1:],
        all_v[-1:],
        kv_cache,
        jnp.asarray([kv_len], jnp.int32),
        jnp.arange(pages_per_seq, dtype=jnp.int32),
        jnp.asarray([0, 1], jnp.int32),
        jnp.asarray([1, 1, 1], jnp.int32),
        sm_scale=sm_scale,
        sliding_window=None,
        d_block_sizes=(1, 3072, 1, 3072),
    )

    logits = (q_f32 @ k_f32.T) * sm_scale
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    want = probs @ v_f32

    got = np.asarray(out[0], np.float32)
    rel_err = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    assert rel_err < 2e-2, (
        f"rel_err={rel_err:.4e} (bkv_csz last-tile int16 wraparound?)"
    )

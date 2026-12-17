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
"""Unit tests for sliding-window support in flash_attention/kernel.py."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.flash_attention import kernel
from vllm_torchtpu.kernels.flash_attention.kernel import (
    BlockSizes,
    SegmentIds,
    _block_overlaps_window,
    _swa_grid_kv_blocks,
    flash_attention,
    mha_reference_no_custom_vjp,
)


def test_block_overlaps_window_bidirectional_exact_boundaries():
    """Exact tile-skipping predicate for symmetric |q - k| < sliding_window."""
    assert bool(_block_overlaps_window(0, 128, 4, 128, 513, causal=False))
    # K tile 5 covers [640, 767]: min |q - k| = 640 - 127 = 513 -> skipped.
    assert not bool(_block_overlaps_window(0, 128, 5, 128, 513, causal=False))
    # Symmetric: Q tile 5 covers [640, 767], K tile 0 covers [0, 127] -> skipped.
    assert not bool(_block_overlaps_window(5, 128, 0, 128, 513, causal=False))
    assert bool(_block_overlaps_window(5, 128, 1, 128, 513, causal=False))


def test_block_overlaps_window_causal():
    """Causal SWA skips both future tiles and past tiles outside window."""
    assert not bool(_block_overlaps_window(5, 128, 6, 128, 513, causal=True))
    assert not bool(_block_overlaps_window(5, 128, 0, 128, 513, causal=True))
    assert bool(_block_overlaps_window(5, 128, 1, 128, 513, causal=True))


@pytest.mark.parametrize("causal", [False, True])
def test_mha_reference_sliding_window_and_segments(causal):
    """mha_reference_no_custom_vjp enforces causal and symmetric SWA with segments."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    seq_len = 24
    window = 5
    q = jax.random.normal(k1, (1, 4, seq_len, 16)) * 0.2
    k = jax.random.normal(k2, (1, 2, seq_len, 16)) * 0.2
    v = jax.random.normal(k3, (1, 2, seq_len, 16)) * 0.2
    seg = jnp.array([[1] * 14 + [2] * 10], dtype=jnp.int32)
    seg_ids = SegmentIds(q=seg, kv=seg)

    with jax.default_matmul_precision("float32"):
        out = mha_reference_no_custom_vjp(
            q,
            k,
            v,
            segment_ids=seg_ids,
            causal=causal,
            sliding_window=window,
            sm_scale=1.0,
        )

    k_np = np.repeat(np.asarray(k), 2, axis=1)
    v_np = np.repeat(np.asarray(v), 2, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", np.asarray(q), k_np)
    r = np.arange(seq_len)[:, None]
    c = np.arange(seq_len)[None, :]
    seg_np = np.asarray(seg[0])
    mask = seg_np[:, None] == seg_np[None, :]
    if causal:
        mask &= (c <= r) & ((r - c) < window)
    else:
        mask &= np.abs(r - c) < window
    scores = np.where(mask[None, None], scores, -1e30)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    expected = np.einsum("bhqk,bhkd->bhqd", probs, v_np)
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-5, rtol=1e-5)


def test_flash_attention_rejects_non_positive_sliding_window():
    q = jnp.zeros((1, 4, 128, 128), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="sliding_window must be positive"):
        flash_attention(q, q, q, sliding_window=0, vmem_limit_bytes=None)


def test_swa_skips_tuned_params_lookup(monkeypatch):
    """Sliding-window calls must not match full-attention tuned_params_mapping."""
    seq_len = 65536
    qkv = jax.ShapeDtypeStruct((1, 12, seq_len, 128), jnp.bfloat16)
    seg = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)
    selected: list[BlockSizes] = []

    def fail_lookup(_key):
        raise AssertionError("get_tuned_params must not be called for SWA")

    def capture(*args, **_kwargs):
        selected.append(args[8])
        return args[0]

    monkeypatch.setattr(kernel, "get_tuned_params", fail_lookup)
    monkeypatch.setattr(
        kernel.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128, num_sublanes=8, vmem_capacity_bytes=64 * 1024 * 1024
        ),
    )
    monkeypatch.setattr(kernel, "_flash_attention", capture)
    kernel.flash_attention.__wrapped__(
        qkv,
        qkv,
        qkv,
        segment_ids=SegmentIds(q=seg, kv=seg),
        sliding_window=513,
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    assert selected == [BlockSizes.get_default(1, 12, seq_len, seq_len, 128)]


@pytest.mark.parametrize(
    "seq_len,bq,bk,window,causal,expected",
    [
        (8192, 1024, 512, 513, False, 4),
        (4096, 1024, 512, 513, False, 4),
        (1024, 1024, 512, 513, False, 2),
        (8192, 256, 256, 514, False, 7),
        (8192, 1024, 512, 513, True, 3),
        (8192, 1024, 1024, None, False, 8),
    ],
)
def test_swa_grid_kv_blocks(seq_len, bq, bk, window, causal, expected):
    assert _swa_grid_kv_blocks(seq_len, seq_len, bq, bk, window, causal) == expected


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "seq_len,num_kv_heads,head_dim,sliding_window,causal,block_sizes",
    [
        # Shifted SWA grid (grid_kv_blocks < num_kv_blocks): 8 KV blocks -> 3 / 2.
        (2048, 2, 256, 257, False, BlockSizes(256, 256, 256, 1)),
        (2048, 2, 256, 257, True, BlockSizes(256, 256, 256, 1)),
        # Single-step SWA kernel (block_k == kv_seq_len).
        (512, 2, 256, 129, False, BlockSizes(256, 512, 512, 1)),
    ],
)
def test_flash_attention_swa_tpu(
    seq_len, num_kv_heads, head_dim, sliding_window, causal, block_sizes
):
    """Pallas flash_attention matches mha_reference for shifted and single-step SWA."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    q = jax.random.normal(k1, (1, 4, seq_len, head_dim), dtype=jnp.bfloat16) * 0.2
    k = (
        jax.random.normal(k2, (1, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
        * 0.2
    )
    v = (
        jax.random.normal(k3, (1, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
        * 0.2
    )
    half = seq_len // 2
    seg = jnp.array([[1] * half + [2] * (seq_len - half)], dtype=jnp.int32)
    seg_ids = SegmentIds(q=seg, kv=seg)

    out = flash_attention(
        q,
        k,
        v,
        segment_ids=seg_ids,
        causal=causal,
        sliding_window=sliding_window,
        sm_scale=1.0,
        block_sizes=block_sizes,
        vmem_limit_bytes=None,
    )
    with jax.default_matmul_precision("float32"):
        ref = mha_reference_no_custom_vjp(
            q.astype(jnp.float32),
            k.astype(jnp.float32),
            v.astype(jnp.float32),
            segment_ids=seg_ids,
            causal=causal,
            sliding_window=sliding_window,
            sm_scale=1.0,
        )
    np.testing.assert_allclose(
        np.asarray(out, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=2e-2,
        rtol=2e-2,
    )

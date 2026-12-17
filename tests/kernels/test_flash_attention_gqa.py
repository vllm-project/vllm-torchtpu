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
"""Unit tests for GQA/MQA support in flash_attention/kernel.py."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.flash_attention import kernel
from vllm_torchtpu.kernels.flash_attention.kernel import (
    BlockSizes,
    SegmentIds,
    flash_attention,
    mha_reference_no_custom_vjp,
)


@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
@pytest.mark.parametrize("causal", [False, True])
def test_mha_reference_gqa_and_mqa(causal, num_kv_heads):
    """mha_reference_no_custom_vjp supports MHA, GQA, and MQA with segments."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    seq_len = 24
    q = jax.random.normal(k1, (1, 4, seq_len, 16)) * 0.2
    k = jax.random.normal(k2, (1, num_kv_heads, seq_len, 16)) * 0.2
    v = jax.random.normal(k3, (1, num_kv_heads, seq_len, 16)) * 0.2
    seg = jnp.array([[1] * 14 + [2] * 10], dtype=jnp.int32)
    seg_ids = SegmentIds(q=seg, kv=seg)

    with jax.default_matmul_precision("float32"):
        out = mha_reference_no_custom_vjp(
            q, k, v, segment_ids=seg_ids, causal=causal, sm_scale=1.0
        )

    repeats = 4 // num_kv_heads
    k_np = np.repeat(np.asarray(k), repeats, axis=1)
    v_np = np.repeat(np.asarray(v), repeats, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", np.asarray(q), k_np)
    seg_np = np.asarray(seg[0])
    mask = seg_np[:, None] == seg_np[None, :]
    if causal:
        r = np.arange(seq_len)[:, None]
        c = np.arange(seq_len)[None, :]
        mask &= c <= r
    scores = np.where(mask[None, None], scores, -1e30)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    expected = np.einsum("bhqk,bhkd->bhqd", probs, v_np)
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-5, rtol=1e-5)


def test_flash_attention_gqa_validation():
    q = jnp.zeros((1, 4, 128, 128), dtype=jnp.bfloat16)
    k2 = jnp.zeros((1, 2, 128, 128), dtype=jnp.bfloat16)
    v1 = jnp.zeros((1, 1, 128, 128), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="KV head count mismatch"):
        flash_attention(q, k2, v1, vmem_limit_bytes=None)

    k3 = jnp.zeros((1, 3, 128, 128), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="must be divisible by num_kv_heads"):
        flash_attention(q, k3, k3, vmem_limit_bytes=None)


def test_gqa_skips_tuned_params_lookup(monkeypatch):
    """GQA/MQA calls must not match MHA entries in tuned_params_mapping."""
    seq_len = 65536
    q = jax.ShapeDtypeStruct((1, 12, seq_len, 128), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((1, 4, seq_len, 128), jnp.bfloat16)
    seg = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)
    selected: list[BlockSizes] = []

    def fail_lookup(_key):
        raise AssertionError("get_tuned_params must not be called for GQA")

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
        q,
        kv,
        kv,
        segment_ids=SegmentIds(q=seg, kv=seg),
        vmem_limit_bytes=64 * 1024 * 1024,
    )
    assert selected == [BlockSizes.get_default(1, 12, seq_len, seq_len, 128)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_kv_heads,head_dim", [(2, 256), (1, 512)])
def test_flash_attention_gqa_mqa_tpu(num_kv_heads, head_dim):
    """Pallas flash_attention matches mha_reference for GQA and MQA on TPU."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    seq_len = 512
    q = jax.random.normal(k1, (1, 4, seq_len, head_dim), dtype=jnp.bfloat16) * 0.2
    k = (
        jax.random.normal(k2, (1, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
        * 0.2
    )
    v = (
        jax.random.normal(k3, (1, num_kv_heads, seq_len, head_dim), dtype=jnp.bfloat16)
        * 0.2
    )
    seg = jnp.array([[1] * 256 + [2] * 256], dtype=jnp.int32)
    seg_ids = SegmentIds(q=seg, kv=seg)

    out = flash_attention(
        q, k, v, segment_ids=seg_ids, causal=False, sm_scale=1.0, vmem_limit_bytes=None
    )
    with jax.default_matmul_precision("float32"):
        ref = mha_reference_no_custom_vjp(
            q.astype(jnp.float32),
            k.astype(jnp.float32),
            v.astype(jnp.float32),
            segment_ids=seg_ids,
            causal=False,
            sm_scale=1.0,
        )
    np.testing.assert_allclose(
        np.asarray(out, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=2e-2,
        rtol=2e-2,
    )

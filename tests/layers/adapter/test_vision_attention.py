# Copyright 2025 Google LLC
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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.vision_attention import (
    TpuMMEncoderAttention,
    _vision_flash_v2_core,
)


def make_attention(num_heads=2, head_size=4, scale=1.0, num_kv_heads=None):
    attn = TpuMMEncoderAttention.__new__(TpuMMEncoderAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    attn.head_size = head_size
    attn.scale = scale
    return attn


def test_vision_flash_attention_pads_and_builds_segments(monkeypatch):
    calls = {}

    def fake_vision_op(q, k, v, q_seg, kv_seg):
        calls["q"] = q
        calls["k"] = k
        calls["v"] = v
        calls["q_seg"] = q_seg
        calls["kv_seg"] = kv_seg
        return q

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fake_vision_op)

    attn = make_attention(scale=0.5)
    q = torch.arange(1 * 5 * 2 * 4, dtype=torch.float32).reshape(1, 5, 2, 4)
    k = q + 100
    v = q + 200
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)

    out = attn._flash_attention(q, k, v, cu_seqlens)

    assert out.shape == q.shape
    assert calls["q"].shape == (1, 2, 128, 4)
    assert calls["k"].shape == (1, 2, 128, 4)
    assert calls["v"].shape == (1, 2, 128, 4)
    assert calls["q_seg"].shape == (1, 128)
    assert calls["kv_seg"].shape == (1, 128)
    expected = [1, 1, 2, 2, 2] + [3] * (128 - 5)
    assert calls["q_seg"][0].tolist() == expected
    assert calls["kv_seg"][0].tolist() == expected


def test_vision_attention_falls_back_for_cross_attention(monkeypatch):
    def fail_vision_op(*args, **kwargs):
        raise AssertionError("flash path should not handle q_len != kv_len")

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fail_vision_op)

    attn = make_attention()
    query = torch.zeros(1, 1, 8)
    key = torch.zeros(1, 4, 8)
    value = torch.ones(1, 4, 8)

    called = {}

    def fake_native(query, key, value, cu_seqlens, max_seqlen, sequence_lengths):
        called["args"] = (query, key, value, cu_seqlens, max_seqlen, sequence_lengths)
        return torch.full_like(query, 7.0)

    monkeypatch.setattr(attn, "forward_native", fake_native)

    out = attn.forward_oot(query, key, value)

    assert torch.equal(out, torch.full_like(query, 7.0))
    assert called["args"][0] is query
    assert called["args"][1] is key
    assert called["args"][2] is value


def test_vision_attention_v2_routes_bf16_on_v7x_and_preserves_shape(monkeypatch):
    from vllm_torchtpu.layers.adapter import vision_attention as va

    calls = {}

    def fake_v2_op(q, k, v, cu):
        calls["q"] = q
        calls["k"] = k
        calls["v"] = v
        calls["cu"] = cu
        return q

    monkeypatch.delenv("VLLM_TPU_VISION_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(va, "_is_tpu_v7x", lambda: True)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fake_v2_op)

    attn = make_attention(num_heads=16, head_size=64, scale=64**-0.5)
    q = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)
    k = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)
    v = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5, 0], dtype=torch.int32)

    out = attn.forward_oot(q, k, v, cu_seqlens=cu_seqlens)

    assert out.shape == q.shape
    assert calls["q"].shape == (5, 16, 64)
    assert calls["k"].shape == (5, 16, 64)
    assert calls["v"].shape == (5, 16, 64)
    assert calls["cu"].tolist() == [0, 2, 5, 0]
    assert torch.equal(calls["q"], q.reshape(5, 16, 64))


def test_vision_attention_v2_supports_gqa_and_batched_no_cu_seqlens(monkeypatch):
    from vllm_torchtpu.layers.adapter import vision_attention as va

    calls = {}

    def fake_v2_op(q, k, v, cu):
        calls["q"] = q
        calls["k"] = k
        calls["cu"] = cu
        return q

    monkeypatch.delenv("VLLM_TPU_VISION_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(va, "_is_tpu_v7x", lambda: True)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fake_v2_op)

    attn = make_attention(num_heads=8, num_kv_heads=2, head_size=64, scale=0.25)
    q = torch.ones((2, 4, 8, 64), dtype=torch.bfloat16)
    k = torch.ones((2, 4, 2, 64), dtype=torch.bfloat16)
    v = torch.ones((2, 4, 2, 64), dtype=torch.bfloat16)

    out = attn.forward_oot(q, k, v)

    assert out.shape == q.shape
    assert calls["q"].shape == (8, 8, 64)
    assert calls["k"].shape == (8, 2, 64)
    assert calls["cu"].tolist() == [0, 4, 8]
    # Non-default scale (0.25 vs 64**-0.5 = 0.125) folds ratio 2.0 into q.
    assert torch.allclose(calls["q"].float(), torch.full((8, 8, 64), 2.0))


def test_vision_attention_env_v1_overrides_v7x_v2(monkeypatch):
    from vllm_torchtpu.layers.adapter import vision_attention as va

    used = []

    def fake_v1_op(q, k, v, q_seg, kv_seg):
        used.append("v1")
        return q

    def fail_v2_op(*args, **kwargs):
        raise AssertionError(
            "v2 should be bypassed when VLLM_TPU_VISION_ATTN_BACKEND=v1"
        )

    monkeypatch.setenv("VLLM_TPU_VISION_ATTN_BACKEND", "v1")
    monkeypatch.setattr(va, "_is_tpu_v7x", lambda: True)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fake_v1_op)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fail_v2_op)

    attn = make_attention(num_heads=16, head_size=64, scale=64**-0.5)
    q = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)

    out = attn.forward_oot(q, q, q)

    assert out.shape == q.shape
    assert used == ["v1"]


def test_vision_attention_env_v2_raises_on_incompatible_input(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_VISION_ATTN_BACKEND", "v2")
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", lambda *a, **kw: a[0])

    attn = make_attention(num_heads=16, head_size=64, scale=64**-0.5)
    q_f32 = torch.ones((1, 5, 16, 64), dtype=torch.float32)

    with pytest.raises(ValueError, match="VLLM_TPU_VISION_ATTN_BACKEND=v2"):
        attn.forward_oot(q_f32, q_f32, q_f32)


@pytest.mark.tpu_test
def test_vision_flash_v2_core_normalizes_zero_padded_cu_seqlens():
    devices = jax.local_devices()
    if not any(d.platform == "tpu" and d.device_kind == "TPU7x" for d in devices):
        pytest.skip("Flash Attention v2 requires TPU v7x")

    lengths = (63, 129)
    valid_tokens = sum(lengths)
    total_tokens = 256
    heads, dim = 16, 64
    keys = jax.random.split(jax.random.key(11), 3)
    q = jax.random.normal(keys[0], (total_tokens, heads, dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (total_tokens, heads, dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (total_tokens, heads, dim), jnp.bfloat16)
    # Fill trailing bucket padding with large non-zero sentinels.
    q = q.at[valid_tokens:].set(jnp.bfloat16(5.0))
    k = k.at[valid_tokens:].set(jnp.bfloat16(-5.0))
    v = v.at[valid_tokens:].set(jnp.bfloat16(7.0))
    # Zero-padded cu_seqlens matching compiled MMEncoderManager buckets.
    cu_seqlens = jnp.asarray([0, lengths[0], valid_tokens, 0, 0], jnp.int32)

    out = jax.jit(_vision_flash_v2_core)(q, k, v, cu_seqlens)

    # Trailing pad rows must be zeroed out.
    np.testing.assert_array_equal(
        np.asarray(out[valid_tokens:], np.float32),
        np.zeros((total_tokens - valid_tokens, heads, dim), np.float32),
    )
    # Real image rows must match independent per-image FP32 attention.
    expected_parts = []
    start = 0
    for length in lengths:
        stop = start + length
        qs, ks, vs = (x[start:stop].astype(jnp.float32) for x in (q, k, v))
        scores = jnp.einsum(
            "qhd,khd->hqk", qs, ks, precision=jax.lax.Precision.HIGHEST
        ) * (dim**-0.5)
        probs = jax.nn.softmax(scores, axis=-1)
        expected_parts.append(
            jnp.einsum("hqk,khd->qhd", probs, vs, precision=jax.lax.Precision.HIGHEST)
        )
        start = stop
    expected = jnp.concatenate(expected_parts, axis=0)
    np.testing.assert_allclose(
        np.asarray(out[:valid_tokens], np.float32),
        np.asarray(expected, np.float32),
        atol=0.01,
        rtol=0.01,
    )

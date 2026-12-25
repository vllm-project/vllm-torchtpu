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

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

from vllm_torchtpu.layers.adapter import vision_attention
from vllm_torchtpu.layers.adapter.vision_attention import (
    VISION_ATTN_BACKEND_KEY,
    TpuMMEncoderAttention,
    _vision_flash_v2_core,
    vision_attn_backend,
)


def make_attention(
    num_heads=2,
    head_size=4,
    scale=1.0,
    num_kv_heads=None,
    *,
    is_tpu_v7x=False,
    backend="auto",
):
    attn = TpuMMEncoderAttention.__new__(TpuMMEncoderAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    attn.head_size = head_size
    attn.scale = scale
    attn._is_tpu_v7x = is_tpu_v7x
    attn._vision_attn_backend = backend
    attn._v2_geometry_supported = vision_attention.is_supported_by_flash_attention_v2(
        num_heads=num_heads,
        num_kv_heads=attn.num_kv_heads,
        head_dim=head_size,
        q_dtype=jnp.bfloat16,
    )
    return attn


def test_vision_attn_backend_additional_config():
    assert vision_attn_backend(None) == "auto"
    assert vision_attn_backend(SimpleNamespace(additional_config=None)) == "auto"
    assert vision_attn_backend(SimpleNamespace(additional_config={})) == "auto"
    assert (
        vision_attn_backend(
            SimpleNamespace(additional_config={VISION_ATTN_BACKEND_KEY: "v1"})
        )
        == "v1"
    )
    assert (
        vision_attn_backend(
            SimpleNamespace(additional_config={VISION_ATTN_BACKEND_KEY: "V2"})
        )
        == "v2"
    )
    with pytest.raises(ValueError, match=VISION_ATTN_BACKEND_KEY):
        vision_attn_backend(
            SimpleNamespace(additional_config={VISION_ATTN_BACKEND_KEY: "v3"})
        )
    with pytest.raises(ValueError, match=VISION_ATTN_BACKEND_KEY):
        vision_attn_backend(
            SimpleNamespace(additional_config={VISION_ATTN_BACKEND_KEY: True})
        )


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize(
    "backend,chip,heads,kv_heads,dim,error",
    [
        ("v1", pltpu.ChipVersion.TPU_V6E, 16, 16, 64, None),
        ("v2", pltpu.ChipVersion.TPU_7X, 2, 2, 256, None),
        ("invalid", pltpu.ChipVersion.TPU_7X, 16, 16, 64, "must be one of"),
        ("v2", pltpu.ChipVersion.TPU_V6E, 16, 16, 64, "requires TPU v7x"),
        ("v2", pltpu.ChipVersion.TPU_7X, 16, 16, 320, "head_size=320"),
        ("v2", pltpu.ChipVersion.TPU_7X, 15, 4, 64, "num_heads=15"),
        ("v2", pltpu.ChipVersion.TPU_7X, 16, 0, 64, "num_kv_heads=0"),
    ],
)
def test_vision_attention_init_config(
    monkeypatch, backend, chip, heads, kv_heads, dim, error
):
    monkeypatch.setattr(vision_attention, "get_chip_version", lambda: chip)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", object())
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", object())
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={VISION_ATTN_BACKEND_KEY: backend},
    )
    with set_current_vllm_config(config):
        if error:
            with pytest.raises(ValueError, match=error):
                TpuMMEncoderAttention(heads, dim, num_kv_heads=kv_heads)
        else:
            attn = TpuMMEncoderAttention(heads, dim, num_kv_heads=kv_heads)
            assert attn._vision_attn_backend == backend
            assert attn._is_tpu_v7x is (chip == pltpu.ChipVersion.TPU_7X)
            assert attn._v2_geometry_supported is True


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize("dim,expected", [(256, "v2"), (320, "v1")])
def test_auto_dispatch_uses_constructed_geometry(monkeypatch, dim, expected):
    monkeypatch.setattr(
        vision_attention, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X
    )
    calls = []

    def record(backend):
        def op(q, *args):
            calls.append(backend)
            return q

        return op

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", record("v1"))
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", record("v2"))
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        attn = TpuMMEncoderAttention(num_heads=16, head_size=dim)
    q = torch.ones((1, 5, 16, dim), dtype=torch.bfloat16)
    assert attn._vision_attn_backend == "auto"
    assert attn._v2_geometry_supported is (expected == "v2")
    assert attn._can_use_flash_attention_v2(q, q, q, 1, None) is (expected == "v2")
    assert attn.forward_oot(q, q, q).shape == q.shape
    assert calls == [expected]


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
    calls = {}

    def fake_v2_op(q, k, v, cu):
        calls["q"] = q
        calls["k"] = k
        calls["v"] = v
        calls["cu"] = cu
        return q

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fake_v2_op)

    attn = make_attention(
        num_heads=16, head_size=64, scale=64**-0.5, is_tpu_v7x=True, backend="auto"
    )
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
    calls = {}

    def fake_v2_op(q, k, v, cu):
        calls["q"] = q
        calls["k"] = k
        calls["cu"] = cu
        return q

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fake_v2_op)

    attn = make_attention(
        num_heads=16,
        num_kv_heads=4,
        head_size=64,
        scale=0.25,
        is_tpu_v7x=True,
        backend="auto",
    )
    q = torch.ones((2, 4, 16, 64), dtype=torch.bfloat16)
    k = torch.ones((2, 4, 4, 64), dtype=torch.bfloat16)
    v = torch.ones((2, 4, 4, 64), dtype=torch.bfloat16)

    out = attn.forward_oot(q, k, v)

    assert out.shape == q.shape
    assert calls["q"].shape == (8, 16, 64)
    assert calls["k"].shape == (8, 4, 64)
    assert calls["cu"].tolist() == [0, 4, 8]
    # Non-default scale (0.25 vs 64**-0.5 = 0.125) folds ratio 2.0 into q.
    assert torch.allclose(calls["q"].float(), torch.full((8, 16, 64), 2.0))


@pytest.mark.parametrize(
    "backend,v7x,heads,kv_heads,dtype,batched_cu,seq_len,cu_spec,expected",
    [
        ("auto", True, 2, 2, torch.bfloat16, False, 5, None, "v1"),
        ("auto", True, 4, 4, torch.bfloat16, False, 5, None, "v1"),
        ("auto", True, 8, 8, torch.bfloat16, False, 5, None, "v2"),
        ("auto", False, 16, 16, torch.bfloat16, False, 5, None, "v1"),
        ("auto", True, 16, 16, torch.float32, False, 5, None, "v1"),
        ("auto", True, 16, 16, torch.bfloat16, True, 5, (2, 2), "v1"),
        ("auto", False, 16, 4, torch.bfloat16, False, 5, None, "native"),
        ("auto", True, 4, 2, torch.bfloat16, False, 5, None, "native"),
        ("v1", True, 16, 4, torch.bfloat16, False, 5, None, "native"),
        ("v1", True, 16, 16, torch.bfloat16, False, 5, None, "v1"),
        ("v2", True, 2, 2, torch.bfloat16, False, 5, None, "v2"),
        ("v2", True, 16, 16, torch.bfloat16, False, 5, None, "v2"),
        # Small many-slot MHA streams (q_len <= 4096, slots >= 4, q_len <= slots * 64)
        # stay on v1 in auto mode: eager/padded window streams and compiled buckets
        # padded to >= 64 slots at 4K. Streams with < 4 slots, > 4096 tokens, fewer
        # slots (e.g. max_vision_items=8 or 16 at 4K), GQA, or forced v2 route to v2.
        ("auto", True, 8, 8, torch.bfloat16, False, 1024, (16, 16), "v1"),
        ("auto", True, 16, 16, torch.bfloat16, False, 1024, (16, 16), "v1"),
        ("auto", True, 8, 8, torch.bfloat16, False, 4096, (64, 64), "v1"),
        ("auto", True, 16, 16, torch.bfloat16, False, 4096, (64, 258), "v1"),
        ("auto", True, 16, 16, torch.bfloat16, False, 4096, (1, 64), "v1"),
        ("auto", True, 16, 16, torch.bfloat16, False, 128, (2, 2), "v2"),
        ("auto", True, 8, 8, torch.bfloat16, False, 4160, (65, 65), "v2"),
        ("auto", True, 8, 8, torch.bfloat16, False, 4096, (1, 8), "v2"),
        ("auto", True, 16, 16, torch.bfloat16, False, 4096, (1, 16), "v2"),
        ("auto", True, 16, 4, torch.bfloat16, False, 1024, (16, 16), "v2"),
        ("v2", True, 16, 16, torch.bfloat16, False, 1024, (16, 16), "v2"),
    ],
)
def test_vision_attention_dispatch(
    monkeypatch,
    backend,
    v7x,
    heads,
    kv_heads,
    dtype,
    batched_cu,
    seq_len,
    cu_spec,
    expected,
):
    calls = []

    def record(name):
        def op(q, *args):
            calls.append(name)
            return q

        return op

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", record("v1"))
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", record("v2"))
    attn = make_attention(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_size=64,
        scale=64**-0.5,
        is_tpu_v7x=v7x,
        backend=backend,
    )
    monkeypatch.setattr(attn, "forward_native", record("native"))
    batch = 2 if batched_cu else 1
    if cu_spec is None:
        cu = None
    elif batched_cu:
        cu = torch.tensor([0, 2, seq_len], dtype=torch.int32)
    else:
        real_segs, total_slots = cu_spec
        step = seq_len // real_segs
        real = torch.arange(real_segs + 1, dtype=torch.int32) * step
        real[-1] = seq_len
        if total_slots > real_segs:
            pad = torch.full((total_slots - real_segs,), seq_len, dtype=torch.int32)
            cu = torch.cat([real, pad])
        else:
            cu = real
    q = torch.ones((batch, seq_len, heads * 64), dtype=dtype)
    kv = torch.ones((batch, seq_len, kv_heads * 64), dtype=dtype)
    out = attn.forward_oot(q, kv, kv, cu_seqlens=cu)
    assert out.shape == q.shape
    assert calls == [expected]


def test_vision_attention_forced_v2_requires_v7x(monkeypatch):
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", lambda q, *args: q)
    attn = make_attention(num_heads=16, head_size=64, backend="v2", is_tpu_v7x=False)
    q = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires TPU v7x"):
        attn.forward_oot(q, q, q)


@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_size,dtype,q_shape,kv_shape,cu_seqlens",
    [
        (16, 16, 64, torch.float32, (1, 5, 16, 64), (1, 5, 16, 64), None),
        (16, 16, 320, torch.bfloat16, (1, 5, 16, 320), (1, 5, 16, 320), None),
        (15, 4, 64, torch.bfloat16, (1, 5, 15, 64), (1, 5, 4, 64), None),
        (
            16,
            16,
            64,
            torch.bfloat16,
            (2, 5, 16, 64),
            (2, 5, 16, 64),
            torch.tensor([0, 5, 10], dtype=torch.int32),
        ),
        (16, 16, 64, torch.bfloat16, (1, 3, 16, 64), (1, 5, 16, 64), None),
    ],
)
def test_vision_attention_backend_v2_raises_on_incompatible_input(
    monkeypatch,
    num_heads,
    num_kv_heads,
    head_size,
    dtype,
    q_shape,
    kv_shape,
    cu_seqlens,
):
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", lambda *a, **kw: a[0])

    attn = make_attention(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        is_tpu_v7x=True,
        backend="v2",
    )
    q = torch.ones(q_shape, dtype=dtype)
    k = torch.ones(kv_shape, dtype=dtype)
    v = torch.ones(kv_shape, dtype=dtype)

    with pytest.raises(ValueError, match=VISION_ATTN_BACKEND_KEY):
        attn.forward_oot(q, k, v, cu_seqlens=cu_seqlens)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_forced_v2_rejects_each_non_bf16_operand(monkeypatch, index):
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", lambda q, *args: q)
    attn = make_attention(num_heads=16, head_size=64, backend="v2", is_tpu_v7x=True)
    qkv = [torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)] * 3
    qkv[index] = qkv[index].float()
    with pytest.raises(ValueError, match="dtypes"):
        attn.forward_oot(*qkv)


def test_vision_attention_forward_oot_compiles_fullgraph(monkeypatch):
    """Ensure forward_oot traces cleanly under torch.compile(fullgraph=True)."""
    torch._dynamo.reset()

    def fake_v2_op(q, k, v, cu):
        return q + 1

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op_v2", fake_v2_op)

    attn = make_attention(
        num_heads=16, head_size=64, scale=64**-0.5, is_tpu_v7x=True, backend="auto"
    )
    q = torch.ones((1, 5, 16, 64), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 5, 0], dtype=torch.int32)

    def run(q_, k_, v_, cu_):
        return attn.forward_oot(q_, k_, v_, cu_seqlens=cu_)

    compiled = torch.compile(run, fullgraph=True, backend="eager", dynamic=False)
    got = compiled(q, q, q, cu)
    ref = run(q, q, q, cu)
    assert torch.equal(got, ref)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dim", [64, 256])
def test_vision_flash_v2_core_normalizes_zero_padded_cu_seqlens(dim):
    devices = jax.local_devices()
    if not any(d.platform == "tpu" and d.device_kind == "TPU7x" for d in devices):
        pytest.skip("Flash Attention v2 requires TPU v7x")

    lengths = (63, 129)
    valid_tokens = sum(lengths)
    total_tokens = 256
    heads = 16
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


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_heads", [16, 4])
def test_vision_attention_forward_oot_real_v2_op_matches_sdpa(monkeypatch, kv_heads):
    """Run forward_oot through the real pallas::vision_flash_attention_v2 op."""
    import torch_tpu  # noqa: F401

    devices = jax.local_devices()
    if not any(d.platform == "tpu" and d.device_kind == "TPU7x" for d in devices):
        pytest.skip("Flash Attention v2 requires TPU v7x")

    heads, dim = 16, 64
    lengths = (63, 129)
    total_tokens = sum(lengths)
    config = VllmConfig(device_config=DeviceConfig(device="tpu"))
    with set_current_vllm_config(config):
        attn = TpuMMEncoderAttention(
            num_heads=heads, num_kv_heads=kv_heads, head_size=dim, scale=dim**-0.5
        )
    assert attn._is_tpu_v7x
    assert attn._vision_attn_backend == "auto"

    gen = torch.Generator().manual_seed(23)
    q_cpu = torch.randn(
        (1, total_tokens, heads, dim), generator=gen, dtype=torch.bfloat16
    )
    k_cpu = torch.randn(
        (1, total_tokens, kv_heads, dim), generator=gen, dtype=torch.bfloat16
    )
    v_cpu = torch.randn(
        (1, total_tokens, kv_heads, dim), generator=gen, dtype=torch.bfloat16
    )
    cu_cpu = torch.tensor([0, lengths[0], total_tokens], dtype=torch.int32)

    tpu = torch.device("tpu")
    q_tpu, k_tpu, v_tpu, cu_tpu = (
        q_cpu.to(tpu),
        k_cpu.to(tpu),
        v_cpu.to(tpu),
        cu_cpu.to(tpu),
    )

    # vLLM registers its SDPA wrapper on TPU only. Use independent FP32
    # PyTorch SDPA for each image so packed boundaries are checked too.
    parts = []
    for q, k, v in zip(
        q_cpu.split(lengths, dim=1),
        k_cpu.split(lengths, dim=1),
        v_cpu.split(lengths, dim=1),
        strict=True,
    ):
        parts.append(
            torch.nn.functional.scaled_dot_product_attention(
                q.float().transpose(1, 2),
                k.float().transpose(1, 2),
                v.float().transpose(1, 2),
                enable_gqa=kv_heads != heads,
            ).transpose(1, 2)
        )
    expected = torch.cat(parts, dim=1)

    def fail_fallback(*args, **kwargs):
        raise AssertionError("Expected the v2 kernel")

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fail_fallback)
    monkeypatch.setattr(attn, "forward_native", fail_fallback)
    assert attn._can_use_flash_attention_v2(q_tpu, k_tpu, v_tpu, 1, cu_tpu)
    out_oot = attn.forward_oot(q_tpu, k_tpu, v_tpu, cu_seqlens=cu_tpu)
    torch.testing.assert_close(out_oot.cpu().float(), expected, atol=0.02, rtol=0.02)

    torch._dynamo.reset()
    compiled_oot = torch.compile(
        attn.forward_oot, backend="tpu", fullgraph=True, dynamic=False
    )
    out_compiled = compiled_oot(q_tpu, k_tpu, v_tpu, cu_seqlens=cu_tpu)
    torch.testing.assert_close(
        out_compiled.cpu().float(), expected, atol=0.02, rtol=0.02
    )

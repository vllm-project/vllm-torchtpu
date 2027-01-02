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
"""Pre-quantized FP8 KV pass-through in PallasAttentionBackendImpl.forward."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn


@pytest.fixture
def cpu_vllm_config():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _fp8_impl(num_heads: int = 4, num_kv_heads: int = 2, head_size: int = 128):
    return PallasAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=1.0,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
        kv_cache_quantized_dtype=FP8,
    )


def _metadata(q_len: int) -> AttentionMetadata:
    return AttentionMetadata(
        input_positions=torch.arange(q_len, dtype=torch.int32),
        block_tables=torch.zeros(1, dtype=torch.int32),
        seq_lens=torch.tensor([q_len], dtype=torch.int32),
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )


def test_forward_passes_already_quantized_fp8_kv_unchanged(cpu_vllm_config):
    num_heads, num_kv_heads, head_size, q_len = 4, 2, 128, 3
    impl = _fp8_impl(num_heads, num_kv_heads, head_size)
    kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(2, 16, num_kv_heads, head_size, FP8),
        dtype=FP8,
    )
    query = torch.ones(q_len, num_heads * head_size, dtype=BF16)
    key = torch.linspace(-2.0, 2.0, q_len * num_kv_heads * head_size).to(FP8)
    key = key.view(q_len, num_kv_heads * head_size)
    value = torch.linspace(2.0, -2.0, q_len * num_kv_heads * head_size).to(FP8)
    value = value.view(q_len, num_kv_heads * head_size)

    seen: dict[str, torch.Tensor] = {}

    def fake_kernel(_kv_cache, q, k, v, *_args):
        seen["k"] = k.clone()
        seen["v"] = v.clone()
        return torch.ones_like(q)

    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=1.5)
    with (
        patch.object(
            attention, "quantize_kv", wraps=attention.quantize_kv
        ) as quant_spy,
        patch.object(
            PallasAttentionBackendImpl, "_build_rpa_kernel", return_value=fake_kernel
        ),
        patch(
            "vllm_torchtpu.layers.adapter.attention.synchronize_tensors",
            lambda *_args, **_kwargs: None,
        ),
        set_vllm_model_wrapper_context(mesh=SimpleNamespace()),
    ):
        out = impl.forward(
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=_metadata(q_len),
            layer=layer,
        )

    quant_spy.assert_not_called()
    assert out.shape == query.shape
    assert seen["k"].dtype == FP8 and seen["v"].dtype == FP8
    expected_k = key.view(q_len, num_kv_heads, head_size)
    expected_v = value.view(q_len, num_kv_heads, head_size)
    assert torch.equal(seen["k"].view(torch.uint8), expected_k.view(torch.uint8))
    assert torch.equal(seen["v"].view(torch.uint8), expected_v.view(torch.uint8))


def test_forward_rejects_mismatched_fp8_key_and_bf16_value(cpu_vllm_config):
    num_heads, num_kv_heads, head_size, q_len = 4, 2, 128, 3
    impl = _fp8_impl(num_heads, num_kv_heads, head_size)
    kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(2, 16, num_kv_heads, head_size, FP8),
        dtype=FP8,
    )
    query = torch.ones(q_len, num_heads * head_size, dtype=BF16)
    key = torch.ones(q_len, num_kv_heads * head_size, dtype=FP8)
    value = torch.ones(q_len, num_kv_heads * head_size, dtype=BF16)
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=1.5)

    with (
        set_vllm_model_wrapper_context(mesh=SimpleNamespace()),
        pytest.raises(ValueError, match="key in .* but value in .*"),
    ):
        impl.forward(
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=_metadata(q_len),
            layer=layer,
        )

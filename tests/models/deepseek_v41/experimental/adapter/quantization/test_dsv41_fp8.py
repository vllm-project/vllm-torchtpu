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
"""DeepSeek-V4.1's FP8 dense linear method on CPU: load-time requantization."""

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.adapter.linear_common import (
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization.fp8 import (
    VllmFp8LinearMethodTPU,
)


class _Quant:
    weight_block_size = [128, 128]
    activation_scheme = "dynamic"
    is_checkpoint_fp8_serialized = True


def _block_scaled_layer(scale_inv):
    out_dim, in_dim = 128 * scale_inv.shape[0], 128 * scale_inv.shape[1]
    layer = torch.nn.Module()
    layer.logical_widths = None
    layer.weight = torch.nn.Parameter(
        torch.ones(out_dim, in_dim, dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale_inv = torch.nn.Parameter(scale_inv, requires_grad=False)
    # create_weights registers weight_scale over the same data.
    layer.weight_scale = torch.nn.Parameter(scale_inv, requires_grad=False)
    return layer


def test_block_scales_become_per_channel_on_a_transposed_weight():
    scale_inv = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    layer = _block_scaled_layer(scale_inv)

    VllmFp8LinearMethodTPU(_Quant()).process_weights_after_loading(layer)

    # Canonical (k, n) weight, one f32 scale per output channel.
    assert layer.weight.shape == (256, 256)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.shape == (256,)
    assert layer.weight_scale.dtype == torch.float32
    assert layer.weight_scale.is_contiguous()
    assert not hasattr(layer, "weight_scale_inv")
    assert getattr(layer, WEIGHT_FLIPPED_ATTR)
    assert layer.weight_block_size == (1, 256)
    # The dequantized checkpoint is ones times each block's scale; w[i, o]
    # holds checkpoint element [o, i].
    w = layer.weight.float() * layer.weight_scale[None, :]
    for (rows, cols), want in {
        ((0, 128), (0, 128)): 1.0,
        ((0, 128), (128, 256)): 3.0,
        ((128, 256), (0, 128)): 2.0,
        ((128, 256), (128, 256)): 4.0,
    }.items():
        block = w[slice(*rows), slice(*cols)]
        torch.testing.assert_close(
            block.mean(), torch.tensor(want), rtol=0.06, atol=0.05
        )


@pytest.mark.tpu_test
def test_apply_matches_the_dequantized_weight(device):
    """`apply` runs the model's quantized_matmul (a TPU custom op)."""
    torch.manual_seed(0)
    scale_inv = torch.tensor([[0.5, 2.0], [1.0, 0.25]])
    layer = _block_scaled_layer(scale_inv).to(device)
    method = VllmFp8LinearMethodTPU(_Quant())
    method.process_weights_after_loading(layer)
    x = torch.randn(8, 256, dtype=torch.bfloat16)

    out = method.apply(layer, x.to(device)).cpu()

    weight = layer.weight.cpu().float() * layer.weight_scale.cpu()[None, :]
    assert out.shape == (8, 256)
    torch.testing.assert_close(out.float(), x.float() @ weight, rtol=0.1, atol=0.25)


def _owns_storage_of_its_shape(t: torch.Tensor) -> bool:
    return t.storage_offset() == 0 and t.untyped_storage().nbytes() == (
        t.numel() * t.element_size()
    )


def test_runtime_weight_and_scale_own_buffers_of_their_shape():
    """The flipped weight and the per-channel scale get buffers of their own
    shape. vLLM's replace_parameter copies a tensor that fits into the loaded
    parameter's storage; on torch_tpu a parameter backed by a buffer of another
    shape is re-materialized by a standalone as_strided program before every
    compiled forward (see `vllm_torchtpu.utils.fresh_buffer`)."""
    layer = _block_scaled_layer(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    loaded = [layer.weight.untyped_storage(), layer.weight_scale.untyped_storage()]

    VllmFp8LinearMethodTPU(_Quant()).process_weights_after_loading(layer)

    for param, old in zip((layer.weight, layer.weight_scale), loaded):
        assert _owns_storage_of_its_shape(param)
        assert param.untyped_storage().data_ptr() != old.data_ptr()

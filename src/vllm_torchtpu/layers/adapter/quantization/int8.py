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
"""Channel-wise INT8 checkpoint weights (compressed-tensors W8A8 INT8).

The checkpoint stores one symmetric scale per output channel, which is the
layout the FP8 channel-wise path already loads. These methods allocate the
checkpoint weights as int8 and make per-channel INT8 the default runtime
format, so the weights are kept as they are instead of being requantized.
REQUANTIZE_WEIGHT_DTYPE and MOE_REQUANTIZE_WEIGHT_DTYPE still pick another
runtime format when set.
"""

from __future__ import annotations

import torch
from vllm.model_executor.layers.linear import (
    register_weight_loader_v2_supported_method,
)

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8LinearMethodTPU,
    VllmFp8MoEMethodTPU,
)


def _alloc_int8(param: torch.nn.Parameter) -> None:
    """Re-allocate a checkpoint weight as int8, keeping its loader attributes."""
    param.data = torch.empty_like(param.data, dtype=torch.int8)


# vLLM picks weight_loader_v2 by exact class name, so the parent's registration
# does not cover this subclass. Register it so fused layers load per-shard
# channel scales the same way as FP8 channel-wise checkpoints.
@register_weight_loader_v2_supported_method
class VllmInt8LinearMethodTPU(VllmFp8LinearMethodTPU):
    """Dense linear method for channel-wise INT8 checkpoint weights."""

    default_runtime_dtype = "int8"

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        _alloc_int8(layer.weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Reload paths re-enter this hook. Once the weight is in the runtime
        # layout its scale is 1-D and no longer the checkpoint's [out, 1], so
        # return before the INT8 path checks that shape.
        if getattr(layer, WEIGHT_FLIPPED_ATTR, False):
            return
        super().process_weights_after_loading(layer)


class VllmInt8MoEMethodTPU(VllmFp8MoEMethodTPU):
    """MoE method for channel-wise INT8 checkpoint expert weights."""

    default_runtime_dtype = "int8"

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        _alloc_int8(layer.w13_weight)
        _alloc_int8(layer.w2_weight)

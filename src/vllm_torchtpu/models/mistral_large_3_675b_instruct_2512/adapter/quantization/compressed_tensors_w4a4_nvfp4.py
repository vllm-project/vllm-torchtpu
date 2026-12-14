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
"""Compressed-tensors NVFP4 (``nvfp4-pack-quantized``) on TPU.

Compressed-tensors and ModelOpt store the same NVFP4 numbers under different
names: packed E2M1 ``weight_packed`` (ModelOpt ``weight``), per-16 E4M3
``weight_scale``, and a per-tensor ``weight_global_scale`` that is the
*divisor* of ModelOpt's ``weight_scale_2`` multiplier. The methods here
(this linear one and ``VllmCompressedTensorsW4A4Nvfp4MoEMethod``) register the
compressed-tensors parameters (so the checkpoint loads as it does
upstream), rename them to the ModelOpt layout after loading, and hand the
layer to the TPU NVFP4 path in ``layers/adapter/quantization/nvfp4.py``
(W4A16 GMM or quantized matmul). The checkpoint's static input scales are unused.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Fp4,
)

from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4LinearMethod

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        VllmQuantLinearConfig,
    )

# compressed-tensors NVFP4 is always block-16 (`_is_nvfp4_format`).
NVFP4_GROUP_SIZE = 16


def rename_parameter(layer: torch.nn.Module, old: str, new: str) -> None:
    param = getattr(layer, old)
    delattr(layer, old)
    layer.register_parameter(new, torch.nn.Parameter(param.data, requires_grad=False))


def global_scale_to_multiplier(
    layer: torch.nn.Module, divisor_name: str, multiplier_name: str
) -> None:
    """Replace a compressed-tensors global-scale divisor with ModelOpt's
    multiplier, keeping one value per shard."""
    divisor = getattr(layer, divisor_name).data.to(torch.float32)
    delattr(layer, divisor_name)
    layer.register_parameter(
        multiplier_name, torch.nn.Parameter(1.0 / divisor, requires_grad=False)
    )


def mark_unloaded(layer: torch.nn.Module, name: str) -> None:
    """NaN-fill a global scale so a value the checkpoint never supplied is
    refused after loading (``require_loaded``)."""
    getattr(layer, name).data.fill_(float("nan"))


def require_loaded(layer: torch.nn.Module, name: str) -> None:
    if bool(torch.isnan(getattr(layer, name).data).any()):
        raise ValueError(
            f"NVFP4 {name} was not loaded for every shard of {type(layer).__name__}."
        )


def drop_parameters(layer: torch.nn.Module, *names: str) -> None:
    for name in names:
        if hasattr(layer, name):
            delattr(layer, name)


@register_weight_loader_v2_supported_method
class VllmCompressedTensorsW4A4Nvfp4LinearMethod(VllmNvfp4LinearMethod):
    """Compressed-tensors NVFP4 dense linear on TPU (W4A16)."""

    def __init__(self, quant_config: Any, linear_config: VllmQuantLinearConfig):
        # The parent reads only the group size from its ModelOpt config.
        modelopt_view = SimpleNamespace(group_size=NVFP4_GROUP_SIZE)
        # pyrefly: ignore[bad-argument-type]
        super().__init__(modelopt_view, linear_config)
        self.quant_config = quant_config
        # Read by upstream's create_weights: register the input global scales
        # the checkpoint carries (unused by the W4A16 matmul).
        self.use_a16 = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        CompressedTensorsW4A4Fp4.create_weights(
            self,  # pyrefly: ignore[bad-argument-type]
            layer=layer,
            output_partition_sizes=output_partition_sizes,
            input_size_per_partition=input_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        # VllmNvfp4LinearMethod refuses a NaN (unloaded) shard after loading.
        mark_unloaded(layer, "weight_global_scale")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        rename_parameter(layer, "weight_packed", "weight")
        global_scale_to_multiplier(layer, "weight_global_scale", "weight_scale_2")
        drop_parameters(layer, "input_global_scale")
        super().process_weights_after_loading(layer)


__all__ = ["VllmCompressedTensorsW4A4Nvfp4LinearMethod"]

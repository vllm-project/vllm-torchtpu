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
"""MiMo-V2's routed experts: split MXFP4 under `quant_method: fp8`.

The checkpoints declare `quant_method: fp8, store_dtype: mxfp4`: block-128 fp8
linears and MXFP4 routed experts. The shared `VllmFp8Config` rejects every
`store_dtype`. `allow_fp8_store_dtype_mxfp4`, which `../patch.py` installs for
the MiMo-V2 architectures only, lets it take `mxfp4` and serve those experts
with `VllmSplitMxfp4MoEMethod`; a config without `store_dtype` is unchanged.
"""

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import VllmMxfp4MoEMethod
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)

# Set on `VllmFp8Config` once `allow_fp8_store_dtype_mxfp4` has wrapped it.
_INSTALLED = "_mimo_v2_store_dtype_mxfp4"


def kmajor_e8m0_scale(scale_u8: torch.Tensor) -> torch.Tensor:
    """E8M0 block scales `[..., N, K/32]` -> exact FP32 `[..., K/32, 1, N]`,
    the gmm_v2 rhs scale layout."""
    scale = e8m0_to_fp32_bits(scale_u8).transpose(-1, -2).contiguous()
    return fresh_buffer(scale.unsqueeze(-2))


class VllmSplitMxfp4MoEMethod(VllmMxfp4MoEMethod):
    """MXFP4 experts from split, bias-free gate/up/down checkpoints (MiMo-V2).

    Allocates upstream's `Mxfp4MoEMethod` weights (w13 holds w1 then w3 as
    contiguous halves) and serves the checkpoint's own E2M1 codes and block-32
    E8M0 scales: the codes
    are unpacked to native fp4 in gmm_v2's K-major layout and each scale byte
    becomes its exact FP32 power of two, so nothing is requantized (a coarser
    requantization block rounds every block whose scale is below its group's
    maximum). Runs the layer's own activation.
    """

    def _resolve_tpu_activation(self, layer) -> str:
        activation_str = super()._resolve_tpu_activation(layer)
        if activation_str == "swigluoai":
            raise NotImplementedError(
                "Split MXFP4 experts hold [gate; up] halves, not the interleaved "
                "swigluoai layout."
            )
        return activation_str

    def process_weights_after_loading(self, layer: torch.nn.Module):
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not layer.moe_config.has_bias, "split MXFP4 experts have no bias"
        unpadded = self.moe.intermediate_size_per_partition_unpadded
        if unpadded not in (None, self.moe.intermediate_size_per_partition):
            # Unloaded padding scale bytes could decode to inf and the padded
            # zero weights to NaN.
            raise NotImplementedError(
                "split MXFP4 experts with a padded intermediate size "
                f"({unpadded} -> {self.moe.intermediate_size_per_partition})"
            )
        activation_str = self._set_tpu_activation(layer)

        w13 = load_kmajor_fp4(fresh_buffer(layer.w13_weight.data))
        w2 = load_kmajor_fp4(fresh_buffer(layer.w2_weight.data))
        w13_scale = kmajor_e8m0_scale(layer.w13_weight_scale.data)
        w2_scale = kmajor_e8m0_scale(layer.w2_weight_scale.data)
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)
        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale,
                    layer.w2_weight_scale,
                ]
            )
        logger.info_once(
            "Split MXFP4 MoE weights served as native fp4, block-32 scales: "
            f"w13={list(w13.shape)}, w2={list(w2.shape)}, "
            f"w13_scale={list(w13_scale.shape)}, w2_scale={list(w2_scale.shape)}"
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
        )


def allow_fp8_store_dtype_mxfp4() -> None:
    """Let `VllmFp8Config` take `store_dtype: mxfp4` and serve the routed
    experts of such a config with `VllmSplitMxfp4MoEMethod`. Idempotent.
    """
    if getattr(VllmFp8Config, _INSTALLED, False):
        return
    from_config = VllmFp8Config.from_config.__func__
    checkpoint_quant_method = VllmFp8Config._get_checkpoint_quant_method

    def _from_config(cls, config: dict[str, Any]) -> VllmFp8Config:
        if config.get("store_dtype") != "mxfp4":
            return from_config(cls, config)
        # `VllmFp8Config.__init__` rejects any store_dtype; upstream
        # `Fp8Config.__init__` only stores it, so set it after construction.
        rest = {key: value for key, value in config.items() if key != "store_dtype"}
        quant_config = from_config(cls, rest)
        quant_config.store_dtype = "mxfp4"
        return quant_config

    def _get_checkpoint_quant_method(self, layer, prefix):
        if (
            self.store_dtype == "mxfp4"
            and isinstance(layer, RoutedExperts)
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )
        ):
            # The routed experts are stored as split MXFP4 (MiMo-V2).
            return VllmSplitMxfp4MoEMethod(self.get_moe_config(layer))
        return checkpoint_quant_method(self, layer, prefix)

    # pyrefly types the attribute as the bound classmethod, not the descriptor.
    # pyrefly: ignore[bad-assignment]
    VllmFp8Config.from_config = classmethod(_from_config)
    VllmFp8Config._get_checkpoint_quant_method = _get_checkpoint_quant_method
    setattr(VllmFp8Config, _INSTALLED, True)

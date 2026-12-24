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
"""Hybrid MXFP8 (linear -> BF16) + NVFP4 (MoE) quantization config for MiniMax-M3.1.

Registered on demand via `TPUMiniMaxM3Config` and the model adapter setup hook:
- Linear layers (`LinearBase`): load MXFP8 E4M3 weight + E8M0 `[1, 32]` scale
  (`weight_scale_inv` remapped to `weight_scale`), dequantize to BF16 in
  `process_weights_after_loading`, store in TPU canonical `[K, N]` layout, and
  drop the scale tensor to reclaim HBM.
- Routed MoE experts (`RoutedExperts`): delegate to `VllmMiniMaxNvfp4MoEMethod`
  (subclass of `VllmNvfp4MoEMethod`), supporting `compressed-tensors` NVFP4
  (`group_size=16`, reciprocal `weight_scale_2 = 1 / weight_global_scale`,
  `swigluoai_uninterleave -> swigluoai`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
    set_weight_attrs,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import VllmUnquantizedConfig
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)

MXFP8_BLOCK_SIZE = 32
NVFP4_GROUP_SIZE = 16


def dequantize_mxfp8_to_bf16(
    weight_fp8: torch.Tensor,
    weight_scale_inv_u8: torch.Tensor,
    block_size: int = MXFP8_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize MXFP8 `[N, K]` weight + `[N, K//B]` uint8 e8m0 scale -> BF16."""
    if weight_fp8.ndim != 2 or weight_scale_inv_u8.ndim != 2:
        raise ValueError("MXFP8 weight and scale must be 2-D tensors")
    if weight_scale_inv_u8.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 e8m0 scale tensor, got {weight_scale_inv_u8.dtype}"
        )
    n, k = weight_fp8.shape
    if k % block_size != 0:
        raise ValueError(f"in_features={k} must be divisible by {block_size}")
    expected_scale_shape = (n, k // block_size)
    if tuple(weight_scale_inv_u8.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_scale_inv shape {tuple(weight_scale_inv_u8.shape)} != "
            f"{expected_scale_shape}"
        )
    scale_f32 = e8m0_to_fp32_bits(weight_scale_inv_u8)  # [N, K//B]
    w_f32 = weight_fp8.to(torch.float32).reshape(n, k // block_size, block_size)
    return (w_f32 * scale_f32.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)


def nvfp4_global_scale_to_scale2(weight_global_scale: torch.Tensor) -> torch.Tensor:
    """Convert compressed-tensors `weight_global_scale` -> ModelOpt `weight_scale_2`."""
    gscale_f32 = weight_global_scale.to(torch.float32)
    if torch.any(gscale_f32 == 0):
        raise ValueError(
            "weight_global_scale must be non-zero for reciprocal conversion"
        )
    return 1.0 / gscale_f32


@register_weight_loader_v2_supported_method
class VllmMxfp8LinearMethod(LinearMethodBase):
    """MXFP8 `[1, 32]` linear layer dequantized to BF16 at load time on TPU."""

    def __init__(self, block_size: int = MXFP8_BLOCK_SIZE) -> None:
        self.block_size = block_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        if input_size_per_partition % self.block_size != 0:
            raise ValueError(
                f"MXFP8 input_size_per_partition={input_size_per_partition} "
                f"must be divisible by block_size={self.block_size}."
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.weight_block_size = (1, self.block_size)  # type: ignore[attr-defined]
        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        scale_cols = input_size_per_partition // self.block_size
        # MXFP8 block size is [1, 32]: output_dim=0 has the exact same partition
        # layout as `weight` (1:1 rows across Q/K/V/index_q/index_k and gate/up),
        # while input_dim=1 is divided by 32 and sharded 1:1 by RowParallelLinear.
        # Store e8m0 scale bytes as uint8; MiniMaxM3Model.load_weights bitcasts
        # float8_e8m0fnu -> uint8 and remaps weight_scale_inv -> weight_scale.
        scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                scale_cols,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        set_weight_attrs(scale, {"scale_block_size": (1, self.block_size)})
        layer.register_parameter("weight_scale", scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        tpu_layer = cast("TpuLinear", layer)
        scale_u8 = tpu_layer.weight_scale.data
        if scale_u8.dtype != torch.uint8:
            scale_u8 = scale_u8.view(torch.uint8)
        w_bf16 = dequantize_mxfp8_to_bf16(
            tpu_layer.weight.data, scale_u8, block_size=self.block_size
        )
        # Canonical TPU [K, N] layout for direct (M, K) @ (K, N) matmul.
        w_kn = w_bf16.transpose(0, 1).contiguous()
        replace_parameter(
            layer,
            "weight",
            torch.nn.Parameter(w_kn, requires_grad=False),
        )
        if hasattr(layer, "weight_scale"):
            delattr(layer, "weight_scale")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = cast(torch.Tensor, layer.weight)
        out = torch.matmul(x.to(weight.dtype), weight)
        if bias is not None:
            out = out + bias
        return out


class VllmMiniMaxNvfp4MoEMethod(VllmNvfp4MoEMethod):
    """NVFP4 MoE adapter for MiniMax-M3.1 compressed-tensors experts."""

    # Keep MiniMax NVFP4 experts on the native block-16 W4A16 gmm_v2 path
    # (do not redirect to W4A8 fused-EP requantization via ambient env flags).
    allow_fused_ep: bool = False
    _use_compact_u8_scales: bool = True

    def __init__(
        self,
        quant_config: VllmMxfp8Config,
        moe_config: Any,
    ) -> None:
        nvfp4_cfg = VllmNvfp4Config(
            is_checkpoint_nvfp4_serialized=True,
            exclude_modules=list(quant_config.ignored_layers),
            group_size=quant_config.group_size,
        )
        super().__init__(nvfp4_cfg, moe_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if envs.MOE_REQUANTIZE_BLOCK_SIZE is not None:
            raise ValueError(
                "MiniMax-M3.1 on TPU requires native block-16 NVFP4 weights "
                "without requantization; unset MOE_REQUANTIZE_BLOCK_SIZE "
                f"(got {envs.MOE_REQUANTIZE_BLOCK_SIZE})."
            )
        tpu_layer = cast("TpuRoutedExperts", layer)
        vllm_config = get_current_vllm_config_or_none()
        # Under `--load-format dummy`, `super().process_weights_after_loading`
        # initializes valid positive scales via `_initialize_dummy_quantized_weights`.
        if vllm_config is None or vllm_config.load_config.load_format != "dummy":
            # compressed-tensors checkpoints store quant scale (`weight_global_scale`);
            # VllmNvfp4MoEMethod expects dequant scale (`weight_scale_2 = 1 / s`).
            tpu_layer.w13_weight_scale_2.data.copy_(
                nvfp4_global_scale_to_scale2(tpu_layer.w13_weight_scale_2.data)
            )
            tpu_layer.w2_weight_scale_2.data.copy_(
                nvfp4_global_scale_to_scale2(tpu_layer.w2_weight_scale_2.data)
            )
        super().process_weights_after_loading(layer)


class VllmMxfp8Config(QuantizationConfig, VllmQuantConfig):
    """TPU quantization config for MiniMax-M3.1 hybrid MXFP8 + NVFP4 checkpoints."""

    def __init__(
        self,
        *,
        activation_scheme: str = "dynamic",
        weight_block_size: tuple[int, int] = (1, MXFP8_BLOCK_SIZE),
        ignored_layers: list[str] | None = None,
        group_size: int = NVFP4_GROUP_SIZE,
        moe_quant_algo: str | None = "NVFP4",
        moe_quant_format: str | None = "nvfp4-pack-quantized",
    ) -> None:
        super().__init__()
        self.activation_scheme = activation_scheme
        self.weight_block_size = tuple(weight_block_size)
        self.ignored_layers = list(ignored_layers or [])
        self.group_size = int(group_size)
        self.moe_quant_algo = moe_quant_algo
        self.moe_quant_format = moe_quant_format

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return cast(QuantizationMethods, "mxfp8")

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> VllmMxfp8Config:
        block = config.get("weight_block_size") or [1, MXFP8_BLOCK_SIZE]
        raw_ignored = list(
            config.get("ignored_layers") or config.get("modules_to_not_convert", [])
        )
        # Strip the VL `language_model.` wrapper prefix so text-only layer names match.
        ignored: list[str] = []
        for entry in raw_ignored:
            ignored.append(entry)
            if entry.startswith("language_model."):
                ignored.append(entry[len("language_model.") :])
        return cls(
            activation_scheme=str(config.get("activation_scheme", "dynamic")),
            weight_block_size=(int(block[0]), int(block[1])),
            ignored_layers=list(dict.fromkeys(ignored)),
            group_size=int(config.get("group_size", NVFP4_GROUP_SIZE)),
            moe_quant_algo=config.get("moe_quant_algo"),
            moe_quant_format=config.get("moe_quant_format"),
        )

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, Attention):
            return None
        if isinstance(layer, LinearBase):
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            if self.weight_block_size[0] != 1:
                raise NotImplementedError(
                    f"VllmMxfp8LinearMethod requires row block size 1, got "
                    f"weight_block_size={list(self.weight_block_size)}."
                )
            return VllmMxfp8LinearMethod(block_size=self.weight_block_size[1])
        if isinstance(layer, RoutedExperts):
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                raise NotImplementedError(
                    f"MiniMax-M3.1 on TPU does not support unquantized routed "
                    f"experts (layer {prefix!r} is in ignored_layers)."
                )
            if str(self.moe_quant_algo or "").upper() != "NVFP4":
                raise NotImplementedError(
                    f"Unsupported MiniMax-M3.1 moe_quant_algo={self.moe_quant_algo!r}; "
                    "this TPU implementation supports only 'NVFP4' routed experts."
                )
            if self.moe_quant_format not in (None, "nvfp4-pack-quantized"):
                raise NotImplementedError(
                    f"Unsupported MiniMax-M3.1 moe_quant_format="
                    f"{self.moe_quant_format!r}; supported: 'nvfp4-pack-quantized'."
                )
            if self.group_size != NVFP4_GROUP_SIZE:
                raise NotImplementedError(
                    f"Unsupported MiniMax-M3.1 NVFP4 group_size={self.group_size}; "
                    f"only group_size={NVFP4_GROUP_SIZE} is supported."
                )
            return VllmMiniMaxNvfp4MoEMethod(
                self,
                self.get_moe_config(layer),
            )
        return None

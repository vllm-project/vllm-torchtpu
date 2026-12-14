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
"""The unquantized MoE kernel's "swigluoai_uninterleave" activation.

Copied from `VllmUnquantizedFusedMoEMethod` in
vllm_torchtpu/layers/adapter/quantization/unquantized.py at commit
498a0df735a0; changes: `_resolve_tpu_activation` and
`process_weights_after_loading`'s `w13_interleave` line are this model's
additions, installed only for MiniMax-M3's architectures by `patch.py`
instead of living unconditionally on the shared class. model.py sets
`activation="swigluoai_uninterleave"` on its FusedMoE layer (w13 is [all
gates; all ups], unlike gpt-oss's interleaved checkpoints), which is the only
way a layer reaches this code.
"""

from typing import TYPE_CHECKING, cast

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    prebuild_fused_moe_kernel,
    resolve_activation_name,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
    )

logger = init_logger(__name__)

# The constants of the fused MoE kernels' "swigluoai" (megablox gmm_v2).
_KERNEL_SWIGLUOAI = {"swiglu_alpha": 1.702, "swiglu_limit": 7.0, "swiglu_beta": 1.0}


def resolve_tpu_activation(self: "VllmUnquantizedFusedMoEMethod", layer) -> str:
    """vLLM's swigluoai_uninterleave is the kernels' swigluoai on a w13 of
    [all gates; all ups], which process_weights_after_loading keeps.

    Replaces `VllmUnquantizedFusedMoEMethod._resolve_tpu_activation`; falls
    back to the mixin's default directly (no other architecture sets this
    activation, so this patched class never needs the unpatched override).
    """
    if resolve_activation_name(layer.activation) != "swigluoai_uninterleave":
        return TpuMoEActivationMixin._resolve_tpu_activation(self, layer)
    got = {key: getattr(layer.moe_config, key) for key in _KERNEL_SWIGLUOAI}
    if got != _KERNEL_SWIGLUOAI:
        raise NotImplementedError(
            f"swigluoai_uninterleave with {got}: the fused MoE kernels "
            f"implement {_KERNEL_SWIGLUOAI} only."
        )
    return "swigluoai"


def process_weights_after_loading(
    self: "VllmUnquantizedFusedMoEMethod", layer: torch.nn.Module
) -> None:
    """Replaces `VllmUnquantizedFusedMoEMethod.process_weights_after_loading`.

    Identical to main except `w13_interleave`, which reads the raw
    `layer.activation` (not the kernel name `_set_tpu_activation` resolves
    to) so "swigluoai_uninterleave" (this model) is not deinterleaved like
    gpt-oss's raw "swigluoai".
    """
    assert isinstance(layer, RoutedExperts)
    layer = cast("TpuRoutedExperts", layer)
    if (
        getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        and getattr(layer.w13_weight, WEIGHT_FLIPPED_ATTR, False)
        and getattr(layer.w2_weight, WEIGHT_FLIPPED_ATTR, False)
    ):
        return  # already flipped; reload paths replace Parameter objects

    # Pre-compute activation string: layer.activation is a MoEActivation
    # enum in v0.17.1 but the Pallas kernel expects a plain string.
    # Resolve here, outside torch.compile.
    activation_str = self._set_tpu_activation(layer)

    w13_weight = layer.w13_weight.data
    w2_weight = layer.w2_weight.data

    # gpt-oss checkpoints interleave the gate and up rows of w13.
    w13_interleave = resolve_activation_name(layer.activation) == "swigluoai"
    if w13_interleave:
        w1_weight = w13_weight[:, ::2, :]
        w3_weight = w13_weight[:, 1::2, :]
        w13_weight = torch.cat([w1_weight, w3_weight], dim=1)

    w13_weight = w13_weight.transpose(1, 2).contiguous()
    w2_weight = w2_weight.transpose(1, 2).contiguous()

    # Pad each w13 half (gate, up) to a multiple of 128 so the fused GMM
    # kernel's sub-view of the up half lands on a tile boundary.
    half = w13_weight.shape[-1] // 2
    aligned_half = (half + 127) // 128 * 128
    if aligned_half != half:
        pad = w13_weight.new_zeros((*w13_weight.shape[:-1], aligned_half - half))
        w13_weight = torch.cat(
            [w13_weight[..., :half], pad, w13_weight[..., half:], pad], dim=-1
        ).contiguous()
        pad2 = w2_weight.new_zeros(
            (w2_weight.shape[0], aligned_half - half, w2_weight.shape[2])
        )
        w2_weight = torch.cat([w2_weight, pad2], dim=1).contiguous()

    layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
    setattr(layer.w13_weight, WEIGHT_FLIPPED_ATTR, True)
    setattr(layer.w2_weight, WEIGHT_FLIPPED_ATTR, True)
    setattr(layer, WEIGHT_FLIPPED_ATTR, True)

    if self.moe.has_bias:
        assert layer.w13_bias is not None and layer.w2_bias is not None
        w13_bias = layer.w13_bias.data
        w2_bias = layer.w2_bias.data

        if w13_interleave:
            w1_bias = w13_bias[:, ::2]
            w3_bias = w13_bias[:, 1::2]
            w13_bias = torch.cat([w1_bias, w3_bias], dim=1)

        if aligned_half != half:
            bpad = w13_bias.new_zeros((*w13_bias.shape[:-1], aligned_half - half))
            w13_bias = torch.cat(
                [w13_bias[..., :half], bpad, w13_bias[..., half:], bpad], dim=-1
            ).contiguous()

        layer.w13_bias = torch.nn.Parameter(
            w13_bias.unsqueeze(1).to(torch.float32),
            requires_grad=False,
        )
        layer.w2_bias = torch.nn.Parameter(
            w2_bias.unsqueeze(1).to(torch.float32),
            requires_grad=False,
        )

    if layer.w13_weight.device.type == "tpu":
        to_sync = [layer.w13_weight, layer.w2_weight]
        if self.moe.has_bias:
            assert layer.w13_bias is not None and layer.w2_bias is not None
            to_sync.append(layer.w13_bias)
            to_sync.append(layer.w2_bias)
        synchronize_tensors(to_sync)

    logger.info_once(
        "Unquantized weights transposed for GMM kernel: "
        f"w13={list(layer.w13_weight.shape)}, "
        f"w2={list(layer.w2_weight.shape)}"
    )
    if layer.moe_config.moe_parallel_config.use_ep:
        moe_routing.validate_linear_ep_placement(layer)
    moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
    prebuild_fused_moe_kernel(
        topk_weights_float32=self._tpu_topk_weights_float32,
        topk=layer.moe_config.experts_per_token,
        activation=activation_str,
        use_ep=layer.moe_config.moe_parallel_config.use_ep,
        skip_padded_tokens=self._skip_padded_tokens,
        # Skipping filters by the valid-row count, passed as row_info.
        has_row_info=self._skip_padded_tokens,
    )

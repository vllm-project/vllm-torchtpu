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
# Copied from src/vllm_torchtpu/layers/adapter/quantization/mxfp4.py
# at commit e1f83adb291c56d5a862f172a9c0ff88d3c03039
# (the code the DeepSeek-V4.1 agentx server was measured with). Temporary copy:
# graduation merges it back into
# src/vllm_torchtpu/layers/adapter/quantization/mxfp4.py.
"""DeepSeek-V4.1's MXFP4 routed-expert method: the fused EP W4A8 path.

The checkpoint's FP4 experts are dequantized, padded and requantized to the
block-512 K-major layout the model-owned fused EP kernel reads
(`..fused_moe_ep`, `...kernels.fused_moe_v2`). Every layer is armed at weight
load or the server refuses to start, so no layer runs the grouped matmul.
"""

from math import lcm
from typing import TYPE_CHECKING, Any, cast

import jax.numpy as jnp
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import quantize_native_fp4_kmajor
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
)
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
    VllmMxfp4MoEMethod,
    _dequantize_mxfp4_packed_on_device,
)
from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from ... import plan
from ...kernels.fused_moe_v2.host import fp4_scale_rows
from ..fused_moe_ep import (
    FUSED_MOE_EP_OP_ATTR,
    fused_moe_ep,
    fused_moe_ep_supported,
    fused_moe_ep_unsupported_reason,
    hash_topk_ids_operand,
    prebuild_fused_moe_ep,
    register_score_bias_buffer,
    score_bias_operand,
)
from .static_scale import materialize_static_scale

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)


# The fused EP W4A8 block; the serving policy admits no other.
REQUANTIZED_BLOCK_SIZE = 512


def _row_padded_flat_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """[E, K/block, 1, N] -> the kernel's row-padded flat [E * rows, N].

    rows is K/block rounded up to the f32 sublane tile (fp4_scale_rows); the
    padding rows are zero and the kernel never reads them. Materialize the
    logical shape once at load time so the runtime does not copy the view
    before every compiled step.
    """
    experts, blocks, _, n = scale.shape
    rows = fp4_scale_rows(blocks, 1, padded=True)
    padded = torch.nn.functional.pad(scale.squeeze(2), (0, 0, 0, rows - blocks))
    flat = padded.reshape(experts * rows, n).clone()
    return materialize_static_scale(flat)


# TODO(upstream): Replace this subclass with upstream vLLM's MXFP4 method once
# vLLM natively supports DeepSeek-V4 split w1/w3/w2 checkpoint loading.
class VllmDeepseekV4Mxfp4MoEMethod(VllmMxfp4MoEMethod):
    """DeepSeek-V4 MXFP4 MoE quantization and weight loading method."""

    rhs_quant_dtype = jnp.float4_e2m1fn

    def __init__(self, moe: FusedMoEConfig, *, fused_ep: bool):
        if not fused_ep:
            raise NotImplementedError(
                "the experimental DeepSeek-V4.1 TPU model serves "
                "deepseek_v41.moe=fused_ep_w4a8 only"
            )
        super().__init__(moe)

    @property
    def supports_internal_mk(self) -> bool:
        # An armed layer owns its own dispatch and combine, so vLLM must not
        # bracket it with an all-gather/reduce-scatter of its own.
        return enable_pipelined_collective_and_compute() or fused_moe_ep_supported(self)

    def _prebuild_w4a8(
        self,
        layer: RoutedExperts,
        activation: str,
        w13_weight_padded: torch.Tensor,
        w2_weight_padded: torch.Tensor,
        orig_intermediate_size: int,
    ) -> Any:
        """Admit the fused EP layout before the weights are quantized to it.

        Runs on the padded but still-dequantized tensors: the requantized
        layout is a function of their shapes and the block size, so admission
        needs nothing lossy to have happened yet, and the meta tensors below
        describe exactly what `_requantize_native_fp4` goes on to produce.
        Shapes are read off those tensors rather than recomputed so the two
        cannot drift apart. Returns the op; raises when the layer is refused.
        """
        if not layer.moe_config.moe_parallel_config.use_ep:
            raise ValueError("Explicit fused EP requires expert parallelism")
        block = REQUANTIZED_BLOCK_SIZE
        if min(block, orig_intermediate_size) != block:
            # w2 would be quantized at a smaller block than w13, and the op
            # closes over one `rhs_qb` that both matmuls read.
            raise ValueError("fused_ep_w4a8 requires matching w1/w2 block sizes")
        experts, hidden, w13_channels = w13_weight_padded.shape
        inter = w2_weight_padded.shape[1]
        # Torch stores two FP4 values per element of a `float4_e2m1fn_x2`
        # tensor, so every shape here has its LAST axis halved against the
        # logical one; the scales are unpacked f32 and keep theirs.
        weights = (
            torch.empty(
                (experts, hidden, w13_channels // 2),
                dtype=torch.float4_e2m1fn_x2,
                device="meta",
            ),
            torch.empty(
                (experts, inter, hidden // 2),
                dtype=torch.float4_e2m1fn_x2,
                device="meta",
            ),
            torch.empty(
                (experts, hidden // block, 1, w13_channels),
                dtype=torch.float32,
                device="meta",
            ),
            torch.empty(
                (experts, inter // block, 1, hidden), dtype=torch.float32, device="meta"
            ),
        )
        op = prebuild_fused_moe_ep(
            layer,
            topk=layer.moe_config.experts_per_token,
            renormalize=layer.renormalize,
            activation=activation,
            weight_format="fp4",
            rhs_qb=block,
            weights=weights,
            supplies_hash_ids=True,
            # _dequantize_and_pad zero-fills each gate/up half and down K.
            # Only opt into the kernel's supported trailing-block contract.
            logical_intermediate_size=(
                orig_intermediate_size
                if block == 512
                and 0 < orig_intermediate_size < inter
                and orig_intermediate_size % 256 == 0
                and inter - orig_intermediate_size < block
                else None
            ),
            # DeepseekV41MoE mirrors bias_vl onto vision layers; the forward
            # below then hands the kernel one bias row per token.
            row_score_bias=getattr(layer, "bias_vl", None) is not None,
        )
        if op is None:
            raise ValueError(
                "Explicit fused_ep_w4a8 is unsupported for this layer; "
                "see the admission reason above"
            )
        return op

    def _resolve_tpu_activation(self, layer) -> str:
        # This variant runs the clamped kernel, so the string is not
        # recoverable from layer.activation alone -- resolving it at apply
        # time instead of storing it here would silently drop the clamp.
        activation_str = super()._resolve_tpu_activation(layer)
        if activation_str.lower() in ("silu", "silu_and_mul", "swiglu"):
            return "silu_and_mul_with_clamp"
        return activation_str

    def _dequantize_and_pad(
        self,
        layer: "TpuRoutedExperts",
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int
    ]:
        """Dequantize staged shards, concatenate w13, and pad to strided block
        boundaries: on the device the shards sit on when
        VLLM_TPU_MXFP4_DEVICE_DEQUANT is on, else on CPU."""
        assert isinstance(layer.w13_weight, torch.Tensor)
        assert isinstance(layer.w13_weight_scale, torch.Tensor)
        assert isinstance(layer.w2_weight, torch.Tensor)
        assert isinstance(layer.w2_weight_scale, torch.Tensor)
        if plan.value("VLLM_TPU_MXFP4_DEVICE_DEQUANT"):
            work_device = layer.w13_weight.device
            dequantize = _dequantize_mxfp4_packed_on_device
        else:
            work_device = torch.device("cpu")
            dequantize = dequantize_mxfp4_packed
        w1_scale = layer.w13_weight_scale.data.to(work_device)[
            :, : self.intermediate_size, :
        ]
        w3_scale = layer.w13_weight_scale.data.to(work_device)[
            :, self.intermediate_size :, :
        ]
        w2_scale = layer.w2_weight_scale.data.to(work_device)

        # w13 packs w1|w3 as contiguous halves along dim 1, matching how the
        # scales are sliced above.
        w13_packed = layer.w13_weight.data.to(work_device)
        w2_packed = layer.w2_weight.data.to(work_device)
        w1_packed = w13_packed[:, : self.intermediate_size, :]
        w3_packed = w13_packed[:, self.intermediate_size :, :]

        w1_dequant = dequantize(w1_packed, w1_scale, axis=2, out_dtype=torch.bfloat16)
        w3_dequant = dequantize(w3_packed, w3_scale, axis=2, out_dtype=torch.bfloat16)
        w2_dequant = dequantize(w2_packed, w2_scale, axis=2, out_dtype=torch.bfloat16)
        _w13_bias = getattr(layer, "w13_bias", None)
        _w2_bias = getattr(layer, "w2_bias", None)
        w13_bias = _w13_bias.data.to(work_device) if _w13_bias is not None else None
        w2_bias = _w2_bias.data.to(work_device) if _w2_bias is not None else None

        w13_weight = (
            torch.cat([w1_dequant, w3_dequant], dim=1).transpose(1, 2).contiguous()
        )
        w2_weight = w2_dequant.transpose(1, 2).contiguous()

        orig_hidden_size = w2_weight.shape[2]
        orig_intermediate_size = w2_weight.shape[1]
        w13_block_size = REQUANTIZED_BLOCK_SIZE

        # W13's output keeps a 128-channel alignment; W2 contracts over the
        # same dimension and must also contain complete requantization blocks.
        # V4.1's 2304 channels satisfy the former but not a block of 512.
        w2_block_size = min(w13_block_size, orig_intermediate_size)
        intermediate_alignment = lcm(128, w2_block_size)
        intermediate_padded = (
            -(-orig_intermediate_size // intermediate_alignment)
            * intermediate_alignment
        )
        hidden_padded = -(-orig_hidden_size // w13_block_size) * w13_block_size

        w1_weight = w13_weight[:, :, :orig_intermediate_size]
        w3_weight = w13_weight[:, :, orig_intermediate_size:]
        pad_intermediate = intermediate_padded - orig_intermediate_size
        pad_hidden = hidden_padded - orig_hidden_size
        pad_spec_w13 = (0, pad_intermediate, 0, pad_hidden)

        w13_weight_padded = torch.cat(
            [
                torch.nn.functional.pad(w1_weight, pad_spec_w13),
                torch.nn.functional.pad(w3_weight, pad_spec_w13),
            ],
            dim=2,
        )
        w2_weight_padded = torch.nn.functional.pad(
            w2_weight, (0, pad_hidden, 0, pad_intermediate)
        )

        w13_bias_padded = w2_bias_padded = None
        if w13_bias is not None:
            b1, b3 = (
                w13_bias[:, :orig_intermediate_size],
                w13_bias[:, orig_intermediate_size:],
            )
            w13_bias_padded = torch.cat(
                [
                    torch.nn.functional.pad(b1, (0, pad_intermediate)),
                    torch.nn.functional.pad(b3, (0, pad_intermediate)),
                ],
                dim=1,
            ).unsqueeze(1)
        if w2_bias is not None:
            w2_bias_padded = torch.nn.functional.pad(
                w2_bias, (0, pad_hidden)
            ).unsqueeze(1)

        return (
            w13_weight_padded,
            w2_weight_padded,
            w13_bias_padded,
            w2_bias_padded,
            orig_intermediate_size,
        )

    def _requantize_native_fp4(
        self,
        w13_weight_padded: torch.Tensor,
        w2_weight_padded: torch.Tensor,
        orig_intermediate_size: int,
        device: torch.device,
        pack: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize padded tensors to native FP4 K-major layout on TPU.

        `pack=False` leaves the fp4 pairs unpacked as `float4_e2m1fn_x2`,
        which is what the fused EP kernel reads. Same values either way.
        """
        w13_block_size = REQUANTIZED_BLOCK_SIZE
        w2_block_size = min(REQUANTIZED_BLOCK_SIZE, orig_intermediate_size)

        w13_weight_processed, w13_weight_scale = quantize_native_fp4_kmajor(
            w13_weight_padded.to(device), block=w13_block_size, pack=pack
        )
        w2_weight_processed, w2_weight_scale = quantize_native_fp4_kmajor(
            w2_weight_padded.to(device), block=w2_block_size, pack=pack
        )

        return (
            w13_weight_processed,
            w2_weight_processed,
            w13_weight_scale,
            w2_weight_scale,
        )

    def _release_source_weights(self, layer: RoutedExperts):
        del layer.w13_weight, layer.w2_weight
        del layer.w13_weight_scale, layer.w2_weight_scale
        if hasattr(layer, "w13_bias") and hasattr(layer, "w2_bias"):
            del layer.w13_bias, layer.w2_bias

    def process_weights_after_loading(self, layer: torch.nn.Module):
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        device = layer.w13_weight.device

        activation_str = self._set_tpu_activation(layer)

        (
            w13_weight_padded,
            w2_weight_padded,
            w13_bias_padded,
            w2_bias_padded,
            orig_intermediate,
        ) = self._dequantize_and_pad(layer)
        # Decided before the quantization: the fused EP kernel takes the fp4
        # pairs unpacked, which is an argument to the quantizer.
        op = self._prebuild_w4a8(
            layer,
            activation_str,
            w13_weight_padded,
            w2_weight_padded,
            orig_intermediate,
        )
        (
            w13_weight_processed,
            w2_weight_processed,
            w13_weight_scale,
            w2_weight_scale,
        ) = self._requantize_native_fp4(
            w13_weight_padded,
            w2_weight_padded,
            orig_intermediate,
            device,
            pack=False,
        )
        self._release_source_weights(layer)

        layer.w13_weight = torch.nn.Parameter(w13_weight_processed, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight_processed, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(
            w13_weight_scale, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(w2_weight_scale, requires_grad=False)
        if w13_bias_padded is not None and w2_bias_padded is not None:
            layer.w13_bias = torch.nn.Parameter(
                w13_bias_padded.to(device), requires_grad=False
            )
            layer.w2_bias = torch.nn.Parameter(
                w2_bias_padded.to(device), requires_grad=False
            )

        to_sync = [layer.w13_weight, layer.w2_weight]
        if hasattr(layer, "w13_bias") and layer.w13_bias is not None:
            to_sync.append(layer.w13_bias)
        if hasattr(layer, "w2_bias") and layer.w2_bias is not None:
            to_sync.append(layer.w2_bias)
        synchronize_tensors(to_sync)

        logger.info("DeepSeek-V4 MXFP4 weights prepared for fused EP W4A8.")
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=device)

        setattr(self, FUSED_MOE_EP_OP_ATTR, op)
        reason = fused_moe_ep_unsupported_reason(
            layer,
            (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
            ),
            activation_str,
            weight_format="fp4",
            rhs_qb=REQUANTIZED_BLOCK_SIZE,
            supplies_hash_ids=True,
        )
        # Admission already accepted this exact layout on meta tensors, so
        # a mismatch here is a preparation bug rather than a fallback case.
        assert reason is None, (
            "DeepSeek-V4 MXFP4 fused EP prepared weights violate the "
            f"admitted layout: {reason}"
        )
        register_score_bias_buffer(layer)
        # Row-padded scales avoid per-step relayouts; the helper also
        # materializes their storage under the pinned runtime.
        w13_scale = _row_padded_flat_block_scale(layer.w13_weight_scale)
        w2_scale = _row_padded_flat_block_scale(layer.w2_weight_scale)
        layer.register_buffer(
            "_tpu_fused_w13_scale",
            w13_scale,
            persistent=False,
        )
        layer.register_buffer(
            "_tpu_fused_w2_scale",
            w2_scale,
            persistent=False,
        )
        logger.info_once(
            "DeepSeek-V4 MXFP4 fused EP W4A8 enabled: block-%d, row-padded flat scales",
            REQUANTIZED_BLOCK_SIZE,
        )

    def _forward_monolithic_tpu(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = cast("TpuRoutedExperts", layer)
        rows = router_logits.shape[0]
        # This rank's own tokens in and out: the kernel scores, selects,
        # dispatches, runs both matmuls and combines inside one program.
        # `input_ids` select hash-routed and image rows.
        return fused_moe_ep(
            self,
            x,
            layer.w13_weight,
            layer.w2_weight,
            layer._tpu_fused_w13_scale,
            layer._tpu_fused_w2_scale,
            router_logits,
            _with_image_bias(layer, score_bias_operand(layer), input_ids, rows),
            hash_topk_ids_operand(layer, input_ids),
        )


def _with_image_bias(layer, bias, input_ids, rows):
    """`bias` per routed row, `bias_vl` on DeepSeek-V4.1 image rows.

    DeepseekV41MoE mirrors bias_vl onto vision layers; image tokens select
    with it, as upstream's router does. Other layers keep `bias` as is.
    `rows` is the router logits' row count: this rank's own tokens, which
    `input_ids` must match.
    """
    bias_vl = getattr(layer, "bias_vl", None)
    if bias_vl is None:
        return bias
    ids = input_ids.reshape(rows, 1)
    image = (ids >= layer.image_sentinel_lo) & (ids < layer.image_sentinel_hi)
    return torch.where(image, bias_vl.float(), bias.float())

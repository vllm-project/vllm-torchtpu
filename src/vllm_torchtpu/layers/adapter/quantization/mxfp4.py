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
"""
MXFP4 Quantization Support for TPU.

This module provides TPU-compatible MXFP4 quantization for MoE models like
openai/gpt-oss-20b. MXFP4 is a 4-bit floating point format with block-wise
scaling.

== Execution Flow ==

1. MODEL LOADING:
   - vLLM detects quantization="mxfp4" in model config
   - get_tpu_quantization_config() returns VllmMxfp4Config
   - VllmMxfp4Config is registered with vLLM's quantization registry

2. LAYER CREATION:
   - For each RoutedExperts layer, vLLM calls quant_config.get_quant_method(layer)
   - VllmMxfp4Config.get_quant_method() returns VllmMxfp4MoEMethod

3. WEIGHT CREATION:
   - VllmMxfp4MoEMethod.create_weights() is called
   - Allocates w13_weight, w2_weight, scales, and biases

4. WEIGHT LOADING:
   - Weights are loaded from safetensors/checkpoint
   - VllmMxfp4MoEMethod.process_weights_after_loading() is called
   - Dequantizes MXFP4 -> FP32 -> re-quantizes for TPU kernel

5. INFERENCE:
   - VllmMxfp4MoEMethod.apply() is called with input tensor
   - Routes tokens to experts using gating output
   - Calls TPU MoE kernel (GMM or fused MoE)
   - Returns output tensor
"""

from math import lcm
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend as Mxfp4Backend,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

from vllm_torchtpu import envs, expert_placement
from vllm_torchtpu.layers.adapter import expert_load, moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
    quantize_native_fp4_kmajor,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.core.quant_methods import MXFP4, get_tpu_quant_method
from vllm_torchtpu.layers.core.quantization import (
    dequantize_mxfp4_packed,
    dequantize_tensor,
    e8m0_to_fp32_bits,
    materialize_static_scale,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import device_memory_summary, synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)


@register_quantization_config(get_tpu_quant_method(MXFP4))
class VllmMxfp4Config(Mxfp4Config, VllmQuantConfig):
    """
    TPU-specific MXFP4 quantization configuration.

    This class is registered with vLLM's quantization system under the name
    "tpu-mxfp4" and provides TPU-compatible quantization methods for each
    layer type.
    """

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        """Return the base quantization method name."""
        return MXFP4

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        """
        Return the appropriate quantization method for a layer.

        This is called by vLLM during model construction to get the
        quantization handler for each layer.

        Args:
            layer: The layer to quantize.
            prefix: The parameter prefix (e.g., "model.layers.0.mlp").

        Returns:
            A QuantizeMethodBase implementation, or None to skip quantization.
        """
        if isinstance(layer, LinearBase):
            # MXFP4 only quantizes MoE layers, not linear layers.
            # For linear layers (attention projections, etc.), use unquantized method.
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedLinearMethod,
                )

                return VllmUnquantizedLinearMethod()
            # MXFP4 linear layer is not implemented - use unquantized
            logger.warning_once(
                "MXFP4 linear layer is not implemented on TPU - "
                "using unquantized linear method."
            )
            from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                VllmUnquantizedLinearMethod,
            )

            return VllmUnquantizedLinearMethod()

        elif isinstance(layer, RoutedExperts):
            # RoutedExperts is the main use case for MXFP4 (MoE models like GPT-OSS)
            moe_config = self.get_moe_config(layer)
            return VllmMxfp4MoEMethod(moe_config)

        elif isinstance(layer, Attention):
            logger.warning_once(
                "MXFP4 attention layer is not implemented on TPU. "
                "Skipping quantization for this layer."
            )

        return None


def _dequantize_mxfp4_packed_on_device(
    weight_packed: torch.Tensor,
    scale_u8: torch.Tensor,
    axis: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """`dequantize_mxfp4_packed`, bit for bit, without leaving the device.

    Scales are decoded by constructing their float32 bits on the device.
    The fp4 nibbles are decoded with selects rather than a LUT gather.
    Every product is an fp4 value times a power of two, so it is exact in
    fp32 and in bf16.
    """
    scale = e8m0_to_fp32_bits(scale_u8)

    def decode(nibble: torch.Tensor) -> torch.Tensor:
        exponent = (nibble >> 1) & 3
        mantissa = (nibble & 1).to(torch.float32)
        # e2m1: 0, 0.5 | 1, 1.5 | 2, 3 | 4, 6
        magnitude = torch.where(
            exponent == 0,
            mantissa * 0.5,
            torch.where(
                exponent == 1,
                1.0 + mantissa * 0.5,
                torch.where(exponent == 2, 2.0 + mantissa, 4.0 + mantissa * 2.0),
            ),
        )
        return torch.where((nibble & 8) != 0, -magnitude, magnitude)

    packed = weight_packed.to(torch.int32)
    unpacked = torch.stack([decode(packed & 0x0F), decode(packed >> 4)], dim=-1)
    unpacked = unpacked.reshape(*weight_packed.shape[:-1], -1)
    return dequantize_tensor(unpacked, scale, axis, out_dtype)


def _get_activation_str(activation) -> str:
    """Convert MoEActivation enum or string to plain string."""
    return activation.value if hasattr(activation, "value") else str(activation)


class VllmMxfp4MoEMethod(TpuMoEActivationMixin, Mxfp4MoEMethod):
    """
    TPU-specific implementation of MXFP4 MoE quantization.

    Uses is_monolithic=True so vLLM's DefaultMoERunner calls
    apply_monolithic(layer, x, router_logits) directly, bypassing the
    CUDA-only router.select_experts() path.

    Inherits from Mxfp4MoEMethod to reuse its create_weights() method,
    but bypasses its __init__ to avoid the GPU backend assertion.
    """

    # Upstream Mxfp4MoEMethod.__init__ defines is_k3_situ_aiter for GPU AITER kernels.
    # Since __init__ is bypassed on TPU, explicitly define it here as False.
    is_k3_situ_aiter: bool = False

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        # We need to take control of collective communication (AllGather/ReduceScatter)
        # to pipeline them with MoE computation when chunking is enabled.
        return enable_pipelined_collective_and_compute()

    def __init__(self, moe: FusedMoEConfig):
        # Skip Mxfp4MoEMethod.__init__ (GPU backend assertion)
        FusedMoEMethodBase.__init__(self, moe)
        self.mxfp4_backend = Mxfp4Backend.TRITON
        self.apply_monolithic = self._select_monolithic()

    def _select_monolithic(self):
        return self._forward_monolithic_tpu

    def _resolve_tpu_activation(self, layer) -> str:
        # Deliberately not get_fused_moe_activation: that also encodes the
        # situ beta parameters, which this kernel path does not take.
        return _get_activation_str(layer.activation)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert layer.moe_config.has_bias, "MXFP4 quantization requires bias."

        activation_str = self._set_tpu_activation(layer)

        w13_weight = dequantize_mxfp4_packed(
            layer.w13_weight.data.to("cpu"),
            layer.w13_weight_scale.data.to("cpu"),
            axis=-1,
            out_dtype=torch.bfloat16,
        ).to(layer.w13_weight.device)
        w2_weight = dequantize_mxfp4_packed(
            layer.w2_weight.data.to("cpu"),
            layer.w2_weight_scale.data.to("cpu"),
            axis=-1,
            out_dtype=torch.bfloat16,
        ).to(layer.w2_weight.device)

        w13_interleave = activation_str == "swigluoai"
        if w13_interleave:
            w1_weight = w13_weight[:, ::2, :]
            w3_weight = w13_weight[:, 1::2, :]
            w13_weight = torch.cat([w1_weight, w3_weight], dim=1)

        w13_weight = w13_weight.transpose(1, 2).contiguous()
        w2_weight = w2_weight.transpose(1, 2).contiguous()

        layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)

        # Same as `= None`, which torch's stubs reject.
        layer.register_parameter("w13_weight_scale", None)
        layer.register_parameter("w2_weight_scale", None)

        if layer.w13_bias is not None:
            w13_bias = layer.w13_bias.data
            if w13_interleave:
                w1_bias = w13_bias[:, ::2]
                w3_bias = w13_bias[:, 1::2]
                w13_bias = torch.cat([w1_bias, w3_bias], dim=1)

            layer.w13_bias = torch.nn.Parameter(
                w13_bias.unsqueeze(1).to(torch.float32),
                requires_grad=False,
            )
        if layer.w2_bias is not None:
            layer.w2_bias = torch.nn.Parameter(
                layer.w2_bias.data.unsqueeze(1).to(torch.float32),
                requires_grad=False,
            )

        if layer.w13_weight.device.type == "tpu":
            to_sync = [layer.w13_weight, layer.w2_weight]
            if layer.w13_bias is not None:
                to_sync.append(layer.w13_bias)
            if layer.w2_bias is not None:
                to_sync.append(layer.w2_bias)
            synchronize_tensors(to_sync)

        logger.info_once(
            "MXFP4 weights dequantized to bfloat16 and transposed for GMM kernel."
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        prebuild_fused_moe_kernel(
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
        )

    rhs_quant_dtype: Any = None

    def _forward_monolithic_tpu(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        score_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass using GMM kernel."""
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )

        # Step 1: Routing
        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        # input_ids is forwarded for DeepSeek-V4 hash routing; mxfp4 is the only
        # method that supplies it, matching the pre-consolidation behavior.
        topk_weights, topk_ids = moe_routing.route(
            layer, x, router_logits, input_ids=input_ids, score_bias=score_bias
        )

        kwargs = {
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": layer.w13_weight_scale,
            "w2_scale": layer.w2_weight_scale,
            "w1_bias": getattr(layer, "w13_bias", None),
            "w2_bias": getattr(layer, "w2_bias", None),
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "rhs_quant_dtype": self.rhs_quant_dtype,
        }
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(**kwargs)

        return fused_moe_gmm(**kwargs)


REQUANTIZED_BLOCK_SIZE = (
    int(envs.MOE_REQUANTIZE_BLOCK_SIZE) if envs.MOE_REQUANTIZE_BLOCK_SIZE else 512
)


def _row_padded_flat_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """[E, K/block, 1, N] -> the kernel's row-padded flat [E * rows, N].

    rows is K/block rounded up to the f32 sublane tile (fp4_scale_rows); the
    padding rows are zero and the kernel never reads them. Materialize the
    logical shape once at load time so the runtime does not copy the view
    before every compiled step.
    """
    from vllm_torchtpu.kernels.fused_moe.v2.host import fp4_scale_rows

    experts, blocks, _, n = scale.shape
    rows = fp4_scale_rows(blocks, 1, padded=True)
    padded = torch.nn.functional.pad(scale.squeeze(2), (0, 0, 0, rows - blocks))
    flat = padded.reshape(experts * rows, n).clone()
    return materialize_static_scale(flat)


class _ExpertSlice:
    """The experts ``[start, stop)`` of a routed-experts layer's weights.

    Exposes the attributes ``_dequantize_and_pad`` reads (``w13_weight``,
    ``w13_weight_scale``, ``w2_weight``, ``w2_weight_scale`` and the
    optional ``w13_bias`` and ``w2_bias``) as slices along the expert axis,
    so a slice of experts is prepared by the same code as a whole layer.
    """

    def __init__(self, layer: torch.nn.Module, start: int, stop: int):
        for name in (
            "w13_weight",
            "w13_weight_scale",
            "w2_weight",
            "w2_weight_scale",
            "w13_bias",
            "w2_bias",
        ):
            tensor = getattr(layer, name, None)
            setattr(self, name, None if tensor is None else tensor[start:stop])


def _concatenate_experts(parts: list[jax.Array]) -> jax.Array:
    return jnp.concatenate(parts, axis=0)


_concatenate_experts_op: Any = None


def _join_expert_slices(parts: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate prepared expert slices along the expert axis (dim 0).

    FP4 slices (``torch.float4_e2m1fn_x2``) are joined in JAX: torch_tpu's
    ``torch.cat`` aborts on them, because the device buffer holds the
    logical FP4 shape (last axis twice the torch shape) and the concatenation
    output check compares it against the torch shape
    (``tensor_to_buffer.cc``: "Cannot assign buffer of size 1258291200 to
    tensor of shape [96, 5120, 2560]"). Other dtypes use ``torch.cat``.
    """
    global _concatenate_experts_op
    if parts[0].dtype != torch.float4_e2m1fn_x2:
        return torch.cat(parts, dim=0)
    if _concatenate_experts_op is None:
        _concatenate_experts_op = pallas.jax_op(
            "pallas::mxfp4_concatenate_experts", _concatenate_experts
        )
    return _concatenate_experts_op(parts)


def _with_leading_dim(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """A meta tensor of ``tensor``'s shape and dtype with dim 0 set to ``size``."""
    return torch.empty(
        (size, *tensor.shape[1:]), dtype=tensor.dtype, device="meta"
    )


# TODO(upstream): Replace this subclass with upstream vLLM's MXFP4 method once
# vLLM natively supports DeepSeek-V4 split w1/w3/w2 checkpoint loading.
class VllmDeepseekV4Mxfp4MoEMethod(VllmMxfp4MoEMethod):
    """DeepSeek-V4 MXFP4 MoE quantization and weight loading method."""

    rhs_quant_dtype = jnp.float4_e2m1fn

    def __init__(self, moe: FusedMoEConfig, *, fused_ep: bool | None = None):
        super().__init__(moe)
        # None retains other models' legacy admission. DSV41 supplies a
        # resolved decision before any weights are prepared.
        self.fused_ep = fused_ep

    @property
    def supports_internal_mk(self) -> bool:
        # An armed layer owns its own dispatch and combine, so vLLM must not
        # bracket it with an all-gather/reduce-scatter of its own.
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        return enable_pipelined_collective_and_compute() or fused_moe_ep_supported(self)

    def _prebuild_w4a8(
        self,
        layer: RoutedExperts,
        activation: str,
        w13_weight_padded: torch.Tensor,
        w2_weight_padded: torch.Tensor,
        orig_intermediate_size: int,
    ) -> Any | None:
        """Admit the fused EP layout before the weights are quantized to it.

        Runs on the padded but still-dequantized tensors: the requantized
        layout is a function of their shapes and the block size, so admission
        needs nothing lossy to have happened yet, and the meta tensors below
        describe exactly what `_requantize_native_fp4` goes on to produce.
        Shapes are read off those tensors rather than recomputed so the two
        cannot drift apart. Returns the op, or None to leave this layer on GMM.
        """
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FusedEPPolicy,
            prebuild_fused_moe_ep,
        )

        enabled = self.fused_ep
        if enabled is None:
            enabled = envs.USE_MOE_FUSED_EP_KERNEL and envs.MOE_FUSED_EP_ENABLE_W4A8
        if not enabled:
            return None
        if not layer.moe_config.moe_parallel_config.use_ep:
            if self.fused_ep:
                raise ValueError("Explicit fused EP requires expert parallelism")
            return None
        block = REQUANTIZED_BLOCK_SIZE
        if min(block, orig_intermediate_size) != block:
            if self.fused_ep:
                raise ValueError("fused_ep_w4a8 requires matching w1/w2 block sizes")
            # w2 would be quantized at a smaller block than w13, and the op
            # closes over one `rhs_qb` that both matmuls read.
            logger.info_once(
                "DeepSeek-V4 MXFP4 fused EP not engaged: w2's block is "
                "min(%d, intermediate=%d), which differs from w13's %d.",
                block,
                orig_intermediate_size,
                block,
            )
            return None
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
            policy=FusedEPPolicy.REQUIRED if self.fused_ep else FusedEPPolicy.LEGACY,
            # DeepseekV41MoE mirrors bias_vl onto vision layers; the forward
            # below then hands the kernel one bias row per token.
            row_score_bias=getattr(layer, "bias_vl", None) is not None,
            shared_limit=self._shared_limit(layer),
            shared_output_scale=self._shared_output_scale(layer),
        )
        if self.fused_ep and op is None:
            raise ValueError(
                "Explicit fused_ep_w4a8 is unsupported for this layer; "
                "see the admission reason above, or select moe=gmm"
            )
        return op

    @staticmethod
    def _shared_limit(layer) -> float | None:
        """The shared expert's swiglu limit when it runs inside the MoE op.

        DeepSeek-V4 hands the routed and the shared experts one limit, so the
        routed layer's is the shared expert's; the runner checks it again
        against the shared module before every call.
        """
        # The fused EP op is v2 unless push is selected (fused_moe_ep._build_op).
        flag = (
            "MOE_FUSED_EP_PUSH_SHARED_EXPERT"
            if envs.MOE_FUSED_EP_KERNEL_IMPL == "push"
            else "MOE_FUSED_EP_V2_SHARED_EXPERT"
        )
        if not getattr(envs, flag):
            return None
        limit = getattr(layer, "swiglu_limit", None)
        if limit is None:
            raise ValueError(f"{flag} needs a swiglu limit")
        return float(limit)

    @classmethod
    def _shared_output_scale(cls, layer) -> float | None:
        """The routed scale the layer's MoE runner applies before adding the
        shared expert, when the op does both (MOE_FUSED_EP_PUSH_SHARED_ADD):
        the runner records it on the layer (FUSED_MOE_EP_RUNNER_SCALE_ATTR)."""
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_RUNNER_SCALE_ATTR,
        )

        if (
            cls._shared_limit(layer) is None
            or envs.MOE_FUSED_EP_KERNEL_IMPL != "push"
            or not envs.MOE_FUSED_EP_PUSH_SHARED_ADD
        ):
            return None
        return getattr(layer, FUSED_MOE_EP_RUNNER_SCALE_ATTR, None)

    def _resolve_tpu_activation(self, layer) -> str:
        # This variant runs the clamped kernel, so the string is not
        # recoverable from layer.activation alone -- resolving it at apply
        # time instead of storing it here would silently drop the clamp.
        activation_str = super()._resolve_tpu_activation(layer)
        if activation_str.lower() in ("silu", "silu_and_mul", "swiglu"):
            return "silu_and_mul_with_clamp"
        return activation_str

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if expert_placement.apply_to_layer(layer):
            # A layout with spare slots gives this rank more experts than the
            # linear split; the loader fills them through the rewritten map.
            num_experts = layer.local_num_experts
        Mxfp4MoEMethod.create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def _dequantize_and_pad(
        self,
        layer: "TpuRoutedExperts",
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int
    ]:
        """Dequantize staged shards, concatenate w13, and pad to strided block
        boundaries: on the device the shards sit on when
        VLLM_TPU_MXFP4_DEVICE_DEQUANT is set, else on CPU."""
        assert isinstance(layer.w13_weight, torch.Tensor)
        assert isinstance(layer.w13_weight_scale, torch.Tensor)
        assert isinstance(layer.w2_weight, torch.Tensor)
        assert isinstance(layer.w2_weight_scale, torch.Tensor)
        if envs.VLLM_TPU_MXFP4_DEVICE_DEQUANT:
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

        # W13's output needs the GMM tile alignment; W2 contracts over the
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
        which is what the fused EP kernel reads; the GMM path wants the uint8
        packing its `should_unpack` step undoes. Same values either way.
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

    def _prepare_expert_weights(
        self,
        layer: "TpuRoutedExperts",
        activation_str: str,
        device: torch.device,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        Any | None,
    ]:
        """Dequantize, pad and requantize the experts, a slice at a time.

        Every step of the preparation (MXFP4 decode, w1/w3 concatenation,
        transpose, padding, FP4 requantization in blocks along K) works on
        one expert at a time, so preparing the experts in slices and joining
        the results along the expert axis gives the same bits as preparing
        the whole layer at once. The slices bound the device memory of the
        intermediates. Prepared whole, one layer of DeepSeek-V4.1-Flash with
        96 experts per device holds a padded bfloat16 w13 of
        96 x 5120 x 5120 x 2 B = 4.7 GiB and the quantizer's float32 copy of
        it at the same time. A slice of 8 experts holds 1/12 of that. Each
        slice is synchronized before the next one starts, so its
        intermediates are freed. The source weights are released before the
        slices are joined, so the layer's peak is the source weights plus
        the prepared slices, or the prepared slices plus the joined result.

        Args:
            layer: The routed-experts layer whose MXFP4 source weights
                (``w13_weight``, ``w2_weight`` and their scales) are loaded.
            activation_str: The kernel activation name, passed to the fused
                EP admission.
            device: The device the prepared weights are placed on.

        Returns:
            ``(w13, w2, w13_scale, w2_scale, w13_bias, w2_bias, op)``: the
            requantized weights and their float32 block scales, the padded
            biases (``None`` without biases), and the fused EP op, or
            ``None`` when the layer runs the GMM path. The source weights are
            released from ``layer``.
        """
        num_experts = layer.w13_weight.shape[0]
        step = envs.VLLM_TPU_MXFP4_PREPARE_CHUNK_EXPERTS
        if step <= 0 or step >= num_experts:
            step = num_experts
        op = None
        parts = []
        for start in range(0, num_experts, step):
            (
                w13_weight_padded,
                w2_weight_padded,
                w13_bias_padded,
                w2_bias_padded,
                orig_intermediate,
            ) = self._dequantize_and_pad(
                _ExpertSlice(layer, start, min(start + step, num_experts))
            )
            if start == 0:
                # Decided before the quantization, not after: the two paths
                # differ only in whether the fp4 pairs cross the bridge
                # packed, and that is an argument to the quantizer. The
                # admission reads only shapes, so it is given the whole
                # layer's shapes on meta tensors.
                op = self._prebuild_w4a8(
                    layer,
                    activation_str,
                    _with_leading_dim(w13_weight_padded, num_experts),
                    _with_leading_dim(w2_weight_padded, num_experts),
                    orig_intermediate,
                )
            quantized = self._requantize_native_fp4(
                w13_weight_padded,
                w2_weight_padded,
                orig_intermediate,
                device,
                pack=op is None,
            )
            del w13_weight_padded, w2_weight_padded
            part = (*quantized, w13_bias_padded, w2_bias_padded)
            if step < num_experts:
                synchronize_tensors(
                    [t for t in part if t is not None and t.device.type == "tpu"]
                )
            parts.append(part)
        self._release_source_weights(layer)
        if len(parts) == 1:
            return (*parts[0], op)
        joined = tuple(
            None if column[0] is None else _join_expert_slices(list(column))
            for column in zip(*parts)
        )
        del parts
        return (*joined, op)

    def _release_source_weights(self, layer: RoutedExperts):
        del layer.w13_weight, layer.w2_weight
        del layer.w13_weight_scale, layer.w2_weight_scale
        if hasattr(layer, "w13_bias") and hasattr(layer, "w2_bias"):
            del layer.w13_bias, layer.w2_bias

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # TODO(upstream): Extract generic on-disk quantization cache to a
        # standalone utility PR.
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        device = layer.w13_weight.device

        activation_str = self._set_tpu_activation(layer)

        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_OP_ATTR,
            FUSED_MOE_EP_SHARED_LIMIT_ATTR,
            FUSED_MOE_EP_SHARED_SCALE_ATTR,
            fused_moe_ep_unsupported_reason,
            register_score_bias_buffer,
        )

        log_hbm = envs.VLLM_TPU_MXFP4_PREPARE_LOG_HBM and device.type == "tpu"
        hbm_before = device_memory_summary(device) if log_hbm else ""
        (
            w13_weight_processed,
            w2_weight_processed,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias_padded,
            w2_bias_padded,
            op,
        ) = self._prepare_expert_weights(layer, activation_str, device)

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

        # The scales are synchronized too. A scale that stays deferred keeps
        # the graph that produces it, and that graph keeps its device inputs.
        to_sync = [
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        ]
        if hasattr(layer, "w13_bias") and layer.w13_bias is not None:
            to_sync.append(layer.w13_bias)
        if hasattr(layer, "w2_bias") and layer.w2_bias is not None:
            to_sync.append(layer.w2_bias)
        synchronize_tensors(to_sync)

        logger.info(
            "DeepSeek-V4 MXFP4 weights prepared for %s.",
            "fused EP W4A8" if op is not None else "GMM",
        )
        if log_hbm:
            logger.info(
                "MXFP4 prepare HBM | layer=%s | before: %s | after: %s",
                getattr(layer, "layer_name", "?"),
                hbm_before,
                device_memory_summary(device),
            )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=device)
        if op is None:
            prebuild_fused_moe_kernel(
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                use_ep=layer.moe_config.moe_parallel_config.use_ep,
                rhs_quant_dtype=jnp.float4_e2m1fn,
            )

        setattr(self, FUSED_MOE_EP_OP_ATTR, op)
        setattr(
            self,
            FUSED_MOE_EP_SHARED_LIMIT_ATTR,
            None if op is None else self._shared_limit(layer),
        )
        setattr(
            self,
            FUSED_MOE_EP_SHARED_SCALE_ATTR,
            None if op is None else self._shared_output_scale(layer),
        )
        expert_placement.check_layer_served(layer, fused_armed=op is not None)
        if op is not None:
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
            if envs.VLLM_TPU_MXFP4_RELEASE_UNPADDED_SCALES:
                # The fused kernel reads only the row-padded copies above
                # (expert_mover moves those too), so the unpadded float32
                # scales are replaced by empty placeholders: 27.5 MiB per
                # layer of 96 experts, 1.1 GiB over DeepSeek-V4.1-Flash's 40.
                synchronize_tensors([w13_scale, w2_scale])
                for name in ("w13_weight_scale", "w2_weight_scale"):
                    setattr(
                        layer,
                        name,
                        torch.nn.Parameter(
                            torch.empty(
                                (0,), dtype=torch.float32, device=device
                            ),
                            requires_grad=False,
                        ),
                    )
            if expert_placement.expert_slot_table(layer) is not None:
                # The kernel's e_total is this rank's slots times the EP width.
                expert_load.register(
                    layer, physical=layer.w13_weight.shape[0] * layer.moe_config.ep_size
                )
            logger.info_once(
                "DeepSeek-V4 MXFP4 fused EP W4A8 enabled: block-%d, "
                "row-padded flat scales",
                REQUANTIZED_BLOCK_SIZE,
            )

    def _forward_monolithic_tpu(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        score_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            fused_moe_ep,
            fused_moe_ep_supported,
            hash_topk_ids_operand,
            score_bias_operand,
        )

        layer = cast("TpuRoutedExperts", layer)
        rows = router_logits.shape[0]
        if fused_moe_ep_supported(self):
            if self.shared_expert_limit is not None:
                raise RuntimeError(
                    "this layer's fused EP op computes the shared expert too; "
                    "the MoE runner calls forward_monolithic_with_shared_expert"
                )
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
                _mask_padding_logits(router_logits),
                _with_image_bias(layer, score_bias_operand(layer), input_ids, rows),
                hash_topk_ids_operand(layer, input_ids),
                expert_placement.expert_slot_table(layer),
                expert_load.operand(layer),
            )
        return super()._forward_monolithic_tpu(
            layer,
            x,
            router_logits,
            input_ids,
            score_bias=_with_image_bias(
                layer, layer.e_score_correction_bias, input_ids, rows
            ),
        )

    @property
    def shared_expert_limit(self) -> float | None:
        """The swiglu limit of the shared expert this layer's op computes, or
        None when the op does not take the shared expert."""
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_SHARED_LIMIT_ATTR,
        )

        return getattr(self, FUSED_MOE_EP_SHARED_LIMIT_ATTR, None)

    @property
    def shared_expert_output_scale(self) -> float | None:
        """The routed scale this layer's op applies before adding the shared
        expert -- the op then returns that sum alone -- or None."""
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_SHARED_SCALE_ATTR,
        )

        return getattr(self, FUSED_MOE_EP_SHARED_SCALE_ATTR, None)

    @property
    def shared_expert_quantized_down_input(self) -> bool:
        """Whether this layer's op returns the shared expert's quantized down
        input and row scale instead of its output (the v2 kernel); the MoE
        runner then runs the down matmul."""
        return (
            self.shared_expert_limit is not None
            and envs.MOE_FUSED_EP_KERNEL_IMPL != "push"
        )

    def forward_monolithic_with_shared_expert(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        shared_expert: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """(routed, shared) from the one op: `_forward_monolithic_tpu`'s
        routed experts, plus the shared expert (w13, s13, w2, s2) on `x`; or,
        with `shared_expert_output_scale`, shared + routed * that scale."""
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            fused_moe_ep,
            hash_topk_ids_operand,
            score_bias_operand,
        )

        layer = cast("TpuRoutedExperts", layer)
        rows = router_logits.shape[0]
        return fused_moe_ep(
            self,
            x,
            layer.w13_weight,
            layer.w2_weight,
            layer._tpu_fused_w13_scale,
            layer._tpu_fused_w2_scale,
            _mask_padding_logits(router_logits),
            _with_image_bias(layer, score_bias_operand(layer), input_ids, rows),
            hash_topk_ids_operand(layer, input_ids),
            expert_placement.expert_slot_table(layer),
            expert_load.operand(layer),
            shared_expert=shared_expert,
        )


def _mask_padding_logits(router_logits: torch.Tensor) -> torch.Tensor:
    """Router logits with the padding rows of this step set to -inf.

    The fused EP MoE routes a row whose logits are not finite to no expert
    (the same rule that drops replica padding), so a padding row then costs
    no expert weight reads and no exchange. The padding mask comes from the
    stage that compacted the rows, if any (the CED decoder stage passes
    ``token_padding_mask``), else from the runner's per-step mask
    (``token_padding.mark_padding``). Without a mask of the right length the
    logits are returned unchanged. Active only with
    ``TPU_FUSED_MOE_EP_MASK_PADDING``.

    Args:
        router_logits: [rows, experts] logits of this rank's own rows.

    Returns:
        The logits, with every padding row filled with -inf.
    """
    if not envs.TPU_FUSED_MOE_EP_MASK_PADDING:
        return router_logits
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    from vllm_torchtpu.layers.adapter import token_padding

    rows = router_logits.shape[0]
    mask = None
    if is_forward_context_available():
        mask = get_forward_context().additional_kwargs.get("token_padding_mask")
    if mask is None and token_padding._padding_state is not None:
        mask = token_padding._padding_state.get_local_padding_mask(rows)
    if mask is None or mask.shape[0] != rows:
        return router_logits
    return router_logits.masked_fill(mask[:, None], float("-inf"))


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

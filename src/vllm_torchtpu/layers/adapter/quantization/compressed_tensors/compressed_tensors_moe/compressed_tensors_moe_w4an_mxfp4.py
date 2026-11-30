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
import math
import zlib
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
    CompressedTensorsW4A4Mxfp4MoEMethod,
)

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
    requant_load_kmajor_fp4,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
    get_cpu_weight_loader_hook,
    release_memory_to_os,
)
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)


def _prebuild_w4a8(
    layer: "TpuRoutedExperts",
    activation: str,
    configured_block: int | None,
    *,
    device: torch.device,
) -> tuple[Any | None, int | None]:
    """Admit the proposed fused EP layout before requantizing weights."""
    from vllm_torchtpu.layers.adapter.fused_moe_ep import prebuild_fused_moe_ep

    if not (
        envs.USE_MOE_FUSED_EP_KERNEL
        and envs.MOE_FUSED_EP_ENABLE_W4A8
        and layer.moe_config.moe_parallel_config.use_ep
    ):
        return None, configured_block
    from vllm_torchtpu.kernels.fused_moe.v2.host import PACK4, U32_SUBLANE_TILE

    block = (
        U32_SUBLANE_TILE * PACK4 if configured_block is None else int(configured_block)
    )
    experts = layer.w13_weight_packed.shape[0]
    hidden = layer.w13_weight_packed.shape[-1] * 2
    inter = layer.w2_weight_packed.shape[-1] * 2
    if block <= 0 or hidden % block != 0 or inter % block != 0:
        logger.info_once(
            "Compressed-tensors MXFP4 fused EP not engaged: weight block-%d "
            "does not divide hidden=%d and inter=%d; retaining the GMM weight "
            "recipe.",
            block,
            hidden,
            inter,
        )
        return None, configured_block
    # Admission reads only shapes/dtypes; meta tensors avoid allocating weight
    # storage and match Torch's packed K-major FP4 representation.
    weights = (
        torch.empty(
            (experts, hidden, inter),
            dtype=torch.float4_e2m1fn_x2,
            device="meta",
        ),
        torch.empty(
            (experts, inter, hidden // 2),
            dtype=torch.float4_e2m1fn_x2,
            device="meta",
        ),
        torch.empty(
            (experts, hidden // block, 1, 2 * inter),
            dtype=torch.float32,
            device="meta",
        ),
        torch.empty(
            (experts, inter // block, 1, hidden),
            dtype=torch.float32,
            device="meta",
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
        device=device,
    )
    return op, block if op is not None else configured_block


class VllmCompressedTensorsW4ANMxfp4MoEMethod(
    TpuMoEActivationMixin, CompressedTensorsW4A4Mxfp4MoEMethod
):
    """
    TPU compressed-tensors packed-weight W4AN MXFP4 MoE implementation.
    Accommodates both W4A4 and W4A16.
    """

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        # Take ownership of EP collectives for chunked pipelining or when the
        # fused EP kernel owns dispatch and combine directly.
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        return enable_pipelined_collective_and_compute() or fused_moe_ep_supported(self)

    @staticmethod
    def _loaded_data(parameter: torch.nn.Parameter) -> torch.Tensor:
        """Return checkpoint scratch data or an already-materialized weight.

        Normal checkpoint loading uses the CPU scratchpad installed by
        ``get_cpu_weight_loader_hook``. Other loaders, notably vLLM's dummy
        loader, materialize the parameter directly and never invoke that
        hook.
        """
        scratch = getattr(parameter, "_cpu_scratch", None)
        return parameter.data if scratch is None else scratch.data

    def _initialize_dummy_quantized_weights(self, layer: "TpuRoutedExperts") -> None:
        """Use finite, nonzero random FP4 weights for meaningful dummy runs.

        The upstream dummy loader skips integer checkpoint containers. Encode
        independent +/-0.5 values and a power-of-two fan-in scale instead of
        zero experts, which erase token-dependent routed computation. Generate
        on CPU to avoid an extra full-size random tensor in TPU HBM.
        """
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        load_format = vllm_config.load_config.load_format
        load_format = getattr(load_format, "value", load_format)
        if str(load_format).lower() != "dummy":
            return
        seed = zlib.crc32(str(getattr(layer, "layer_name", "experts")).encode())
        seed += 1234 + int(self.moe.ep_rank) * 104729 + int(self.moe.tp_rank)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for packed_param, scale_param in (
            (layer.w13_weight_packed, layer.w13_weight_scale),
            (layer.w2_weight_packed, layer.w2_weight_scale),
        ):
            packed = self._loaded_data(packed_param)
            value = torch.randint(
                0,
                256,
                packed.shape,
                dtype=torch.uint8,
                device="cpu",
                generator=generator,
            )
            value.bitwise_and_(0x88).bitwise_or_(0x11)
            packed.copy_(value)
            fan_in = packed.shape[-1] * 2
            scale_code = 127 - round(0.5 * math.log2(fan_in))
            self._loaded_data(scale_param).fill_(scale_code)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        orig_loader = extra_weight_attrs.get("weight_loader")

        # Inject our optimized TPU CPU weight loader hook
        extra_weight_attrs["weight_loader"] = get_cpu_weight_loader_hook(
            cast("RoutedExperts", layer),
            orig_loader,
            self.moe.tp_size,
            self.moe.tp_rank,
            is_param_transposed=False,
        )

        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def _neutralize_padded_scales(self, layer: "TpuRoutedExperts") -> None:
        """Make unloaded E8M0 padding finite without initializing full buffers.

        The checkpoint loader only writes the logical intermediate width into
        the ``torch.empty`` CPU scratchpads. An untouched padding byte can be
        ``0xff``, which E8M0 conversion maps to infinity and can turn a padded
        zero weight into NaN. Zero only those unloaded scale slices in place;
        do not replace the full parameter/scratch allocation with
        ``torch.zeros``, whose extra initialization caused peak-memory OOMs for
        large models.
        """
        unpadded_size = self.moe.intermediate_size_per_partition_unpadded
        assert unpadded_size is not None
        padded_size = self.moe.intermediate_size_per_partition
        if unpadded_size >= padded_size:
            return
        if unpadded_size % self.group_size != 0:
            raise ValueError(
                "MXFP4 unpadded intermediate size per partition must be "
                f"divisible by {self.group_size}, got {unpadded_size}."
            )

        w13_scale = self._loaded_data(layer.w13_weight_scale)
        w2_scale = self._loaded_data(layer.w2_weight_scale)
        w13_scale[:, unpadded_size:padded_size, :].zero_()
        w13_scale[:, padded_size + unpadded_size : 2 * padded_size, :].zero_()
        w2_scale[:, :, unpadded_size // self.group_size :].zero_()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)

        self._initialize_dummy_quantized_weights(layer)
        self._neutralize_padded_scales(layer)

        # Retrieve scratchpad or directly materialized weights and move to TPU.
        w13_weight_packed = self._loaded_data(layer.w13_weight_packed).to("tpu")
        w13_weight_scale = self._loaded_data(layer.w13_weight_scale).to("tpu")
        w2_weight_packed = self._loaded_data(layer.w2_weight_packed).to("tpu")
        w2_weight_scale = self._loaded_data(layer.w2_weight_scale).to("tpu")

        # Convert e8m0 scales to fp32
        w13_scale = e8m0_to_fp32_bits(w13_weight_scale)
        w2_scale = e8m0_to_fp32_bits(w2_weight_scale)

        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_OP_ATTR,
            fused_moe_ep_unsupported_reason,
            register_fused_scale_buffers,
            register_score_bias_buffer,
        )

        activation_str = self._set_tpu_activation(layer)
        raw_block = envs.MOE_REQUANTIZE_BLOCK_SIZE
        configured_block = int(raw_block) if raw_block is not None else None
        # Preserve the explicit requantization recipe for GMM; automatic
        # requantization commits only for an admitted W4A8 fused EP op.
        op, requant_block = _prebuild_w4a8(
            layer,
            activation_str,
            configured_block,
            device=w13_weight_packed.device,
        )
        if requant_block:
            # The last dim of packed weights is K/2. So K is shape[-1] * 2.
            hidden = w13_weight_packed.shape[-1] * 2
            inter = w2_weight_packed.shape[-1] * 2
            if hidden % requant_block != 0 or inter % requant_block != 0:
                raise ValueError(
                    f"W4A8 requantization needs hidden ({hidden}) and inter ({inter}) "
                    f"to be divisible by block ({requant_block}). "
                    "Padding is not yet supported."
                )

            # Apply XLA fused requantization and kmajor layout shift
            w13_weight, w13_scale_4d = requant_load_kmajor_fp4(
                fresh_buffer(w13_weight_packed), w13_scale, requant_block
            )
            w2_weight, w2_scale_4d = requant_load_kmajor_fp4(
                fresh_buffer(w2_weight_packed), w2_scale, requant_block
            )
        else:

            def _to_kernel_scale(scale: torch.Tensor) -> torch.Tensor:
                # scale shape: [E, N, num_blocks]
                # gmm_v2 scale layout: [E, num_blocks, 1, N]
                return fresh_buffer(scale.movedim(-1, 1).unsqueeze(-2))

            w13_scale_4d = _to_kernel_scale(w13_scale)
            w2_scale_4d = _to_kernel_scale(w2_scale)

            # Unpack to native fp4 in the kernel's K-major layout once at load
            # [E, N, K/2] uint8 -> [E, K, N/2] torch.float4_e2m1fn_x2
            w13_weight = load_kmajor_fp4(fresh_buffer(w13_weight_packed))
            w2_weight = load_kmajor_fp4(fresh_buffer(w2_weight_packed))

        if op is not None:
            assert requant_block is not None
            reason = fused_moe_ep_unsupported_reason(
                layer,
                (w13_weight, w2_weight, w13_scale_4d, w2_scale_4d),
                activation_str,
                weight_format="fp4",
                rhs_qb=requant_block,
            )
            assert reason is None, (
                "Compressed-tensors MXFP4 fused EP prepared weights violate "
                f"the admitted layout: {reason}"
            )

        # Clean up CPU scratchpads
        for parameter in (
            layer.w13_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_packed,
            layer.w2_weight_scale,
        ):
            if hasattr(parameter, "_cpu_scratch"):
                delattr(parameter, "_cpu_scratch")

        # Update layer parameters
        layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale_4d, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale_4d, requires_grad=False)

        # Remove packed attributes
        delattr(layer, "w13_weight_packed")
        delattr(layer, "w2_weight_packed")

        if hasattr(layer, "weight"):
            layer.weight = layer.w13_weight
        layer.w13_bias = None
        layer.w2_bias = None

        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale,
                    layer.w2_weight_scale,
                ]
            )

        release_memory_to_os()

        use_ep = layer.moe_config.moe_parallel_config.use_ep
        if use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=use_ep,
            skip_padded_tokens=True,
        )

        setattr(self, FUSED_MOE_EP_OP_ATTR, op)
        if op is not None:
            register_score_bias_buffer(layer)
            register_fused_scale_buffers(layer)
            logger.info_once(
                "Compressed-tensors MXFP4 fused EP W4A8 enabled: block-%d",
                requant_block,
            )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            fused_moe_ep,
            fused_moe_ep_supported,
            score_bias_operand,
        )

        if fused_moe_ep_supported(self):
            tpu_layer = cast("TpuRoutedExperts", layer)
            return fused_moe_ep(
                self,
                x,
                tpu_layer.w13_weight,
                tpu_layer.w2_weight,
                tpu_layer._tpu_fused_w13_scale,
                tpu_layer._tpu_fused_w2_scale,
                router_logits,
                score_bias_operand(tpu_layer),
                is_sequence_parallel=tpu_layer.moe_config.is_sequence_parallel,
            )

        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )

        return self.apply_with_routing(
            layer,
            x,
            topk_weights,
            topk_ids,
            pipelined=enable_pipelined_collective_and_compute(),
        )

    def apply_with_routing(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        pipelined: bool = False,
    ) -> torch.Tensor:
        """Run experts from preselected routes, including padding masking.

        SP callers gather the small top-k tensors instead of full logits.
        Rows here are in the same global token order as ``x``.
        """
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        # Ensure correct type for routing inputs
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = topk_weights.to(
            torch.float32 if self._tpu_topk_weights_float32 else x.dtype
        )

        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids,
            topk_weights,
            is_local_tensor=pipelined,
            is_sequence_parallel=layer.moe_config.is_sequence_parallel,
        )

        kwargs = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": layer.w13_weight_scale,
            "w2_scale": layer.w2_weight_scale,
            "w1_bias": None,
            "w2_bias": None,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "rhs_quant_dtype": None,
            "skip_padded_tokens": True,
        }
        if pipelined:
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        # Execute GMM Kernel with native fp4 weights and scales
        return fused_moe_gmm(**kwargs)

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
"""NVFP4 (ModelOpt FP4) quantization support for TPU.

Loads NVIDIA ModelOpt NVFP4 checkpoints (packed E2M1 weights + per-16-block
E4M3 scales + per-tensor FP32 global scale) and runs them on the TPU GMM /
quantized-matmul kernels in W4A16 mode (bf16 activations, fp4 weights).
``MOE_REQUANTIZE_BLOCK_SIZE`` changes the MoE weight block size without
changing the GMM activation precision. W4A8 requires both
``USE_MOE_FUSED_EP_KERNEL=1`` and ``MOE_FUSED_EP_ENABLE_W4A8=1``. Only admitted
EP layers default to the kernel's smallest supported weight block when no
explicit block is configured. Refused layers retain their GMM weight recipe.

Design:
  - Reuse upstream `ModelOptNvFp4{LinearMethod,RoutedExperts}.create_weights` for
    parameter registration (packed uint8 weight, E4M3 `weight_scale`, FP32
    `weight_scale_2` global, `input_scale`).
  - `process_weights_after_loading` (pure PyTorch, no JAX): fuse the E4M3 block
    scale with the FP32 global scale into a single FP32 block-16 scale and lay
    it out for the kernel.
  - Unpack the packed uint8 weight to native fp4 (`torch.float4_e2m1fn_x2`) in
    the kernel's K-major layout once here at load (`load_kmajor_fp4`), so the
    forward hands native fp4 straight to the kernel with no per-forward unpack.
    Ordinary and pipelined GMM keep activations in bf16 (W4A16), including
    layers refused by fused EP. Only fused EP MoE v2 uses FP8 activations.

Requires torch_tpu's native `torch.float4_e2m1fn_x2` dtype
(google-pytorch/torch_tpu#1560).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import vllm.model_executor.kernels.linear as linear_kernels
import vllm.model_executor.layers.quantization.modelopt as modelopt_module
from vllm.config.quantization import QuantSpec
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import (
    CkptCtx,
    FormatScheme,
    KNvfp4Static,
    ModelOptLinearMethod,
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.model_executor.parameter import PerTensorScaleParameter
from vllm.model_executor.utils import replace_parameter

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)
from vllm_torchtpu.kernels.megablox import scale_pairs
from vllm_torchtpu.layers.adapter import (
    mkb_layout,
    moe_permute,
    moe_redundant,
    moe_route_trace,
    moe_routing,
    moe_tp_dense,
    token_padding,
)
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    fused_moe_gmm_shared,
    fused_moe_shared_e4m3_ready,
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
    prebuild_fused_moe_shared_kernel,
    prebuild_fused_moe_shared_rs_kernel,
    requant_load_kmajor_fp4,
)
from vllm_torchtpu.layers.adapter.linear_common import quantized_matmul_fp4
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    VllmQuantLinearConfig,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import resolve_online_fp8
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import map_online_fp8
from vllm_torchtpu.layers.core.quant_methods import NVFP4, get_tpu_quant_method
from vllm_torchtpu.layers.core.quantization import (
    dequantize_tensor,
    pack_fp4_indices,
    quantize_tensor_to_fp4,
    unpack_uint8_to_fp4,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import align_to, fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)


def _to_kernel_scale(scale_f32: torch.Tensor) -> torch.Tensor:
    """[*, out, num_blocks] fp32 -> [*, num_blocks, 1, out] fp32 (gmm_v2 rhs
    scale layout), as a fresh contiguous buffer."""
    s = scale_f32.transpose(-1, -2).contiguous()  # [*, num_blocks, out]
    return fresh_buffer(s.unsqueeze(-2))  # [*, num_blocks, 1, out]


def _requant_moe_w4a8(
    w13_u8: torch.Tensor,
    w13_scale_f: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_f: torch.Tensor,
    block: int,
):
    """Requantize NVFP4 MoE weights from native block-16 to block-`block` fp4
    for either W4A16 GMM or W4A8 fused EP execution.

    Dequantizes with the fused block-16 scale, pads the MoE intermediate up to a
    multiple of `block` (zero-pad: w13's two output halves and w2's contracting
    dim; the padded region is zero-weight so it is numerically inert), then
    requantizes to block-`block` fp4. Pure PyTorch, reusing the common fp4
    toolkit (the only fp4 ops that cannot be torch live at the kernel boundary).
    Returns packed (w13_u8, w13_scale_4d, w2_u8, w2_scale_4d).
    """
    H = w13_u8.shape[-1] * 2  # contracting dim of w13
    two_i = w13_u8.shape[1]
    inter = two_i // 2  # MoE intermediate (per expert)
    assert H % block == 0, (
        f"NVFP4 requant needs hidden ({H}) divisible by block ({block})."
    )
    inter_pad = align_to(inter, block) - inter

    # w13: dequant block-16 -> [E, 2I, H] fp32; pad each output half I -> I_pad.
    w13_f = dequantize_tensor(unpack_uint8_to_fp4(w13_u8), w13_scale_f, axis=-1)
    gate, up = w13_f[:, :inter, :], w13_f[:, inter:, :]
    if inter_pad:
        gate = torch.nn.functional.pad(gate, (0, 0, 0, inter_pad))
        up = torch.nn.functional.pad(up, (0, 0, 0, inter_pad))
    w13_idx, w13_s = quantize_tensor_to_fp4(
        torch.cat([gate, up], dim=1), axis=-1, block_size=block
    )
    w13_out = pack_fp4_indices(w13_idx)  # [E, 2*I_pad, H/2]
    w13_scale_4d = _to_kernel_scale(w13_s.to(torch.float32))

    # w2: dequant block-16 -> [E, H, I] fp32; pad contracting dim I -> I_pad.
    w2_f = dequantize_tensor(unpack_uint8_to_fp4(w2_u8), w2_scale_f, axis=-1)
    if inter_pad:
        w2_f = torch.nn.functional.pad(w2_f, (0, inter_pad))
    w2_idx, w2_s = quantize_tensor_to_fp4(w2_f, axis=-1, block_size=block)
    w2_out = pack_fp4_indices(w2_idx)  # [E, H, I_pad/2]
    w2_scale_4d = _to_kernel_scale(w2_s.to(torch.float32))

    return (
        fresh_buffer(w13_out),
        fresh_buffer(w13_scale_4d),
        fresh_buffer(w2_out),
        fresh_buffer(w2_scale_4d),
    )


def _prepare_moe_weights(
    layer, w13_scale_f, w2_scale_f, requant_block, scale_dtype="float32"
):
    """Prepare a candidate weight set without replacing checkpoint tensors."""
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    if requant_block:
        requant_block = int(requant_block)
        hidden, inter = w13.shape[-1] * 2, w2.shape[-1] * 2
        if scale_dtype != "float32" and (
            hidden % scale_pairs.COLUMN_ALIGN
            or 2 * inter % scale_pairs.COLUMN_ALIGN
            or hidden % requant_block
            or inter % requant_block
        ):
            # bf16 scales pair columns half a row apart (scale_pairs), and only
            # the JAX requant writes them.
            raise NotImplementedError(
                f"MOE_REQUANTIZE_SCALE_DTYPE={scale_dtype} needs hidden ({hidden}) "
                f"and 2 x intermediate ({2 * inter}) to be multiples of "
                f"{scale_pairs.COLUMN_ALIGN} and of MOE_REQUANTIZE_BLOCK_SIZE="
                f"{requant_block}."
            )
        if hidden % requant_block == 0 and inter % requant_block == 0:
            w13, s13 = requant_load_kmajor_fp4(
                fresh_buffer(w13), w13_scale_f, requant_block, scale_dtype
            )
            w2, s2 = requant_load_kmajor_fp4(
                fresh_buffer(w2), w2_scale_f, requant_block, scale_dtype
            )
            mode = f"FP4 (jax requant block-{requant_block}, {scale_dtype} scales)"
            return (w13, w2, s13, s2), mode
        # Pad each gate/up half and w2's contracting dimension together.
        w13, s13, w2, s2 = _requant_moe_w4a8(
            w13, w13_scale_f, w2, w2_scale_f, requant_block
        )
        mode = f"FP4 (torch requant block-{requant_block})"
    else:
        w13, w2 = fresh_buffer(w13), fresh_buffer(w2)
        s13, s2 = _to_kernel_scale(w13_scale_f), _to_kernel_scale(w2_scale_f)
        mode = "FP4 (block-16)"
    return (load_kmajor_fp4(w13), load_kmajor_fp4(w2), s13, s2), mode


def _prebuild_w4a8(layer, activation, configured_block):
    """Admit the proposed runtime layout while checkpoint weights are intact."""
    from vllm_torchtpu.layers.adapter.fused_moe_ep import prebuild_fused_moe_ep

    if not (
        envs.USE_MOE_FUSED_EP_KERNEL
        and envs.MOE_FUSED_EP_ENABLE_W4A8
        and layer.moe_config.moe_parallel_config.use_ep
    ):
        return None, configured_block
    from vllm_torchtpu.kernels.fused_moe.v2.host import PACK4, U32_SUBLANE_TILE

    block = U32_SUBLANE_TILE * PACK4 if configured_block is None else configured_block
    hidden = layer.w13_weight.shape[-1] * 2
    inter = layer.w2_weight.shape[-1] * 2
    if block <= 0 or hidden % block:
        logger.info_once(
            "NVFP4 fused EP not engaged: weight block-%d cannot "
            "serve hidden=%d; retaining the GMM weight recipe.",
            block,
            hidden,
        )
        return None, configured_block
    inter = align_to(inter, block)
    experts = layer.w13_weight.shape[0]
    # Admission reads only shapes/dtypes. Meta tensors allocate no weight
    # storage and describe Torch's packed, K-major FP4 representation.
    weights = (
        torch.empty(
            (experts, hidden, inter), dtype=torch.float4_e2m1fn_x2, device="meta"
        ),
        torch.empty(
            (experts, inter, hidden // 2), dtype=torch.float4_e2m1fn_x2, device="meta"
        ),
        torch.empty(
            (experts, hidden // block, 1, 2 * inter), dtype=torch.float32, device="meta"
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
    )
    return op, block if op is not None else configured_block


@register_quantization_config(get_tpu_quant_method(NVFP4))
class VllmNvfp4Config(ModelOptNvFp4Config, VllmQuantConfig):
    """NVFP4 config for TPU. Inherits ModelOpt checkpoint parsing from upstream;
    dispatches layers to TPU-native W4A16 methods."""

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return NVFP4

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        map_online_fp8(self, hf_to_vllm_mapper)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        base_method = self._get_checkpoint_quant_method(layer, prefix)
        return resolve_online_fp8(self, layer, prefix, base_method)

    def _get_checkpoint_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, Attention):
            # NVFP4 attention/kv-cache quantization is not implemented on TPU.
            return None
        if isinstance(layer, LinearBase):
            if self.is_layer_excluded(prefix):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedLinearMethod,
                )

                return VllmUnquantizedLinearMethod()
            return VllmNvfp4LinearMethod(self, self.get_linear_config(layer))
        if isinstance(layer, RoutedExperts):
            if self.is_layer_excluded(prefix):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedFusedMoEMethod,
                )

                return VllmUnquantizedFusedMoEMethod(self.get_moe_config(layer))
            return VllmNvfp4MoEMethod(self, self.get_moe_config(layer))
        return None


class VllmNvfp4MoEMethod(TpuMoEActivationMixin, FusedMoEMethodBase):
    """NVFP4 MoE for TPU: W4A16 GMM or opt-in W4A8 fused EP v2.

    Reuses upstream `ModelOptNvFp4FusedMoE.create_weights` for parameter
    registration. The E2M1 weights are unpacked to native fp4 in the kernel's
    K-major layout at load; the FP8 block scale and FP32 global scale are fused
    into one FP32 scale, with optional weight-block requantization. GMM runs
    with `maybe_quantize_lhs=False`; only admitted fused EP layers use W4A8.
    """

    _use_adaptive_fused_moe: bool = False
    _adaptive_fused_moe_op: torch.library.CustomOpDef | None = None

    def __init__(self, quant_config: VllmNvfp4Config, moe_config):
        # Skip ModelOptNvFp4FusedMoE.__init__ (it selects a GPU experts backend).
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.group_size = quant_config.group_size
        # Upstream create_weights sizes the input-scale params off this; we drop
        # those scales (W4A16), so any value works -- keep False (no global SF).
        self.use_global_sf = False

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        # We need to take control of collective communication (AllGather/ReduceScatter)
        # to pipeline them with MoE computation when chunking is enabled.
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        return (
            enable_pipelined_collective_and_compute()
            or fused_moe_ep_supported(self)
            or adaptive_moe.adaptive_fused_moe_supported(self)
        )

    def get_fused_moe_quant_config(self, layer):
        return None

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        layer.params_dtype = params_dtype
        # Redundant experts (VLLM_TPU_MOE_REDUNDANT_EXPERTS): extra local slots
        # for copies of other ranks' experts; 0 when off.
        num_experts += moe_redundant.prepare(layer)
        # Static expert permutation (VLLM_TPU_MOE_EXPERT_PERMUTATION): permuted
        # global->local expert map before the weights load; off by default.
        moe_permute.prepare(layer)
        ModelOptNvFp4FusedMoE.create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        # Upstream registers the scale params before updating extra_weight_attrs
        # with `quant_method`, so vLLM's MoE weight loader does not see it on the
        # scales and rejects the load. Set them explicitly.
        from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
        from vllm.model_executor.utils import set_weight_attrs

        for name in ("w13_weight_scale", "w2_weight_scale"):
            set_weight_attrs(
                getattr(layer, name),
                {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
            )
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            set_weight_attrs(
                getattr(layer, name),
                {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value},
            )
        moe_redundant.wrap_weight_loaders(layer)
        moe_tp_dense.prepare(layer, hidden_size, intermediate_size_per_partition)
        moe_tp_dense.wrap_weight_loaders(layer)

    def _resolve_tpu_activation(self, layer) -> str:
        activation_str = super()._resolve_tpu_activation(layer)
        if activation_str == "swigluoai":
            raise NotImplementedError(
                "NVFP4 MoE on TPU supports act_and_mul (silu/gelu) layouts; "
                "swigluoai (interleaved) is not implemented."
            )
        return activation_str

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not self.moe.has_bias, "TPU NVFP4 MoE does not support bias."
        assert self.moe.is_act_and_mul, (
            "TPU NVFP4 MoE expects gated (act_and_mul) experts with a "
            "[gate; up] w13 layout and a per-w1/w3 global scale [E, 2]."
        )
        self._use_adaptive_fused_moe = envs.MOE_FUSED_EP_KERNEL_IMPL == "adaptive"
        activation_str = self._set_tpu_activation(layer)

        moe_tp_dense.align_global_scales(layer)
        # --- fuse E4M3 block scale * FP32 per-tensor global -> FP32 block scale.
        # w13: global is [E, 2] (separate w1/w3 per-tensor scales); apply to the
        # gate (first half) and up (second half) output rows respectively.
        w13_scale = layer.w13_weight_scale.data  # [E, 2I, H/group] e4m3
        g13 = layer.w13_weight_scale_2.data.to(torch.float32)  # [E, 2]
        half = w13_scale.shape[1] // 2
        s_gate = w13_scale[:, :half, :].to(torch.float32) * g13[:, 0].view(-1, 1, 1)
        s_up = w13_scale[:, half:, :].to(torch.float32) * g13[:, 1].view(-1, 1, 1)
        w13_scale_f = torch.cat([s_gate, s_up], dim=1)  # [E, 2I, H/group] fp32

        w2_scale = layer.w2_weight_scale.data  # [E, H, I/group] e4m3
        g2 = layer.w2_weight_scale_2.data.to(torch.float32)  # [E]
        w2_scale_f = w2_scale.to(torch.float32) * g2.view(-1, 1, 1)

        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_OP_ATTR,
            fused_moe_ep_unsupported_reason,
            register_fused_scale_buffers,
            register_score_bias_buffer,
        )

        # Preserve main's explicit requantization recipe for the GMM path.
        # Automatic requantization is committed only for an admitted W4A8 op.
        configured_block = envs.MOE_REQUANTIZE_BLOCK_SIZE
        if self._use_adaptive_fused_moe:
            op, requant_block = adaptive_moe.prebuild_adaptive_nvfp4(
                layer, activation_str, configured_block
            )
        else:
            op, requant_block = _prebuild_w4a8(layer, activation_str, configured_block)
        if op is not None and getattr(layer, "_perm_logical_to_physical", None):
            raise NotImplementedError(
                "VLLM_TPU_MOE_EXPERT_PERMUTATION with an admitted fused EP MoE layer"
            )
        if op is not None and getattr(layer, "_rx_plan", None) is not None:
            # USE_MOE_FUSED_EP_KERNEL may be set while this layer stays on the
            # GMM path (op None); an admitted fused EP layer would need the
            # physical expert map, which it does not take.
            raise NotImplementedError(
                "VLLM_TPU_MOE_REDUNDANT_EXPERTS with an admitted fused EP MoE layer"
            )
        scale_dtype = envs.MOE_REQUANTIZE_SCALE_DTYPE
        if scale_dtype != "float32" and (
            not requant_block
            or op is not None
            or envs.TPU_MOE_TP_DENSE_FP4_MAX_TOKENS
            or envs.TPU_MOE_DUAL_LAYOUT_MAX_TOKENS
        ):
            # Those paths read the scales as f32 [..., blocks, 1, N].
            raise NotImplementedError(
                f"MOE_REQUANTIZE_SCALE_DTYPE={scale_dtype} serves the requantized "
                "GMM path only: set MOE_REQUANTIZE_BLOCK_SIZE, and leave NVFP4 "
                "fused EP W4A8, TPU_MOE_TP_DENSE_FP4_MAX_TOKENS and "
                "TPU_MOE_DUAL_LAYOUT_MAX_TOKENS off."
            )
        weights, mode = _prepare_moe_weights(
            layer, w13_scale_f, w2_scale_f, requant_block, scale_dtype
        )
        if op is not None:
            validate_prepared = (
                adaptive_moe.fused_moe_ep_unsupported_reason
                if self._use_adaptive_fused_moe
                else fused_moe_ep_unsupported_reason
            )
            reason = validate_prepared(
                layer,
                weights,
                activation_str,
                weight_format="fp4",
                rhs_qb=requant_block,
            )
            # Admission already accepted the proposed layout. A mismatch in
            # the actual tensors is a preparation bug, not a fallback case.
            if self._use_adaptive_fused_moe and reason is not None:
                raise ValueError(f"adaptive NVFP4 prepared weights: {reason}")
            assert reason is None, (
                f"NVFP4 fused EP prepared weights violate the admitted layout: {reason}"
            )
        w13, w2, w13_scale_4d, w2_scale_4d = weights

        for attr in (
            "w13_weight_scale_2",
            "w2_weight_scale_2",
            "w13_input_scale",
            "w2_input_scale",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)

        # Install only the admitted W4A8 candidate or the original GMM recipe.
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale_4d, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale_4d, requires_grad=False)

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
            f"NVFP4 MoE weights prepared ({mode}): "
            f"w13={list(layer.w13_weight.shape)} ({layer.w13_weight.dtype}), "
            f"w2={list(layer.w2_weight.shape)} ({layer.w2_weight.dtype}), "
            f"w13_scale={list(layer.w13_weight_scale.shape)}, "
            f"w2_scale={list(layer.w2_weight_scale.shape)}, "
            f"group_size={self.group_size}"
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        moe_redundant.install(layer)
        moe_permute.install(layer)
        moe_tp_dense.finalize(layer, w13_scale_4d, activation_str)
        moe_route_trace.register(layer)
        if envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS:
            _log_skip_padded_once()
        if not self._use_adaptive_fused_moe:
            prebuild_fused_moe_kernel(
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                use_ep=layer.moe_config.moe_parallel_config.use_ep,
                native_experts=moe_redundant.native_experts(layer),
            )
            if envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE:
                prebuild_fused_moe_shared_kernel(
                    topk=layer.moe_config.experts_per_token,
                    activation=activation_str,
                    use_ep=layer.moe_config.moe_parallel_config.use_ep,
                    tp_dense=moe_tp_dense.active(layer),
                    native_experts=moe_redundant.native_experts(layer),
                )
                if envs.TPU_MOE_SP_E4M3_LHS:
                    # The e4m3-rows variant SP steps call (apply_monolithic_shared).
                    prebuild_fused_moe_shared_kernel(
                        topk=layer.moe_config.experts_per_token,
                        activation=activation_str,
                        use_ep=layer.moe_config.moe_parallel_config.use_ep,
                        tp_dense=moe_tp_dense.active(layer),
                        native_experts=moe_redundant.native_experts(layer),
                        e4m3_rows=True,
                    )

        if self._use_adaptive_fused_moe:
            self._adaptive_fused_moe_op = op
        else:
            setattr(self, FUSED_MOE_EP_OP_ATTR, op)
        if op is not None:
            register_score_bias_buffer(layer)
            register_fused_scale_buffers(layer)
            logger.info_once("NVFP4 fused EP W4A8 enabled: block-%d", requant_block)
        else:
            logger.info_once(
                "NVFP4 GMM W4A16 enabled: block-%d", requant_block or self.group_size
            )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        from vllm_torchtpu.layers.adapter import moe_tp_only

        if moe_tp_only.handles(layer, x.shape[0], layer.moe_config.experts_per_token):
            # TPU_MOE_EXPERT_LAYOUT=tp (no EP weights) / dual decode steps: the TP copy
            topk_weights, _, logical_ids = self._gmm_route_ids(layer, x, router_logits)
            return moe_tp_only.fused_moe(layer, x, topk_weights, logical_ids, activation_str)
        if self._use_adaptive_fused_moe:
            return adaptive_moe.run_adaptive_fused_moe(
                self,
                x,
                layer.w13_weight,
                layer.w2_weight,
                layer._tpu_fused_w13_scale,
                layer._tpu_fused_w2_scale,
                router_logits,
            )
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            fused_moe_ep,
            fused_moe_ep_supported,
            score_bias_operand,
        )

        if fused_moe_ep_supported(self):
            return fused_moe_ep(
                self,
                x,
                layer.w13_weight,
                layer.w2_weight,
                layer._tpu_fused_w13_scale,
                layer._tpu_fused_w2_scale,
                router_logits,
                score_bias_operand(layer),
            )

        topk_weights, topk_ids, logical_ids = self._gmm_route_ids(
            layer, x, router_logits
        )
        mkb_row = mkb_layout.ep_row(layer)
        if mkb_row is not None:
            # TPU_MINIMAX_M3_MK_BACKBONE: [L, ...] expert stacks + this row,
            # read in the order of the per-layer operands (Kernel A takes the
            # same tensors in the same order).
            w13, w2, s13, s2 = mkb_layout.ep_operands(layer)
            experts_start = layer._experts_start
            mkb_layer = mkb_layout.layer_operand(layer)
            return self._apply_stacked(
                layer, x, w13, w2, s13, s2, topk_weights, topk_ids, logical_ids,
                experts_start, mkb_layer, activation_str,
            )
        kwargs = {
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
        }
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(**kwargs)
        if moe_tp_dense.active(layer):
            return moe_tp_dense.fused_moe(layer, kwargs, logical_ids)

        native = moe_redundant.native_experts(layer)
        from vllm_torchtpu.layers.adapter.dense_fp4_dual import dual_operands

        # TPU_MOE_DUAL_LAYOUT_MAX_TOKENS: the TP-sliced copy, when armed.
        tp_experts = dual_operands(layer)
        if tp_experts is None:
            return fused_moe_gmm(**kwargs, native_experts=native)
        return fused_moe_gmm(**kwargs, native_experts=native, tp_experts=tp_experts)

    def _apply_stacked(
        self, layer, x, w13, w2, s13, s2, topk_weights, topk_ids, logical_ids,
        experts_start, mkb_layer, activation_str,
    ) -> torch.Tensor:
        """apply_monolithic's GMM path over the [L, ...] expert stacks
        (TPU_MINIMAX_M3_MK_BACKBONE; mkb_layout.arm refuses the other paths)."""
        kwargs = {
            "hidden_states": x,
            "w1": w13,
            "w2": w2,
            "w1_scale": s13,
            "w2_scale": s2,
            "w1_bias": None,
            "w2_bias": None,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
        }
        if moe_tp_dense.active(layer):
            return moe_tp_dense.fused_moe(layer, kwargs, logical_ids, mkb_layer=mkb_layer)
        native = moe_redundant.native_experts(layer)
        return fused_moe_gmm(**kwargs, native_experts=native, layer=mkb_layer)

    def _gmm_route(
        self, layer: TpuRoutedExperts, x: torch.Tensor, router_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_weights, topk_ids, _ = self._gmm_route_ids(layer, x, router_logits)
        return topk_weights, topk_ids

    def _gmm_route_ids(
        self, layer: TpuRoutedExperts, x: torch.Tensor, router_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(weights, physical slot ids, logical expert ids); the logical ids
        feed the TP-dense decode experts (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS)."""
        return self.route_physical(layer, *self.route_select(layer, x, router_logits))

    def route_select(
        self, layer: TpuRoutedExperts, x: torch.Tensor, router_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """The routing decision of x's rows: (weights, logical expert ids,
        whether the padded rows' weights are already zero). Row-local, so a
        caller may route a row shard and join the shards' results before
        `route_physical`."""
        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        #
        # Behavior note: this previously called select_experts() without
        # `layer=`, which silently skipped grouped-topk routing for any NVFP4
        # model with use_grouped_topk=True (that attribute is set on every MoE
        # layer at construction, not specific to a quantization scheme, and
        # the other three TPU MoE methods already passed it). moe_routing.route
        # passes `layer` uniformly, which fixes that -- flagging separately as
        # it's a behavior change, not just a refactor.
        skip_padded = envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS
        padding_mask, padding_done = None, False
        if skip_padded and moe_routing.route_glue_taken(
            layer, router_logits, moe_routing._get_topk_weights_dtype(x.dtype)
        ):
            # TPU_MOE_ROUTE_GLUE_KERNEL: the routing kernel zeroes the padded
            # rows' weights (no [T, top_k] XLA select after it).
            padding_mask, padding_done = token_padding.routing_padding_mask(
                router_logits.shape[0]
            )
        topk_weights, topk_ids = moe_routing.route(
            layer, x, router_logits, padding_mask=padding_mask
        )
        return topk_weights, topk_ids, padding_done or not skip_padded

    def route_physical(
        self,
        layer: TpuRoutedExperts,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        padding_done: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`route_select`'s decision over the step's rows as (weights,
        physical slot ids, logical expert ids)."""
        if moe_route_trace.ENABLED:
            moe_route_trace.record(layer, topk_ids)
        if not padding_done:
            # Padded rows get zero weights, so the grouped matmul skips them
            # (skip_padded_tokens) instead of reading their experts' weights.
            topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
                topk_ids, topk_weights
            )
        logical_ids = topk_ids
        if moe_redundant.ENABLED:
            # Logical -> physical slot ids (identity for layers without
            # replicas); experts_start below is then rank * slots.
            topk_ids = moe_redundant.to_physical(layer, topk_ids, topk_weights)
        if moe_permute.ENABLED:
            # Logical -> permuted physical ids; experts_start stays rank * L.
            topk_ids = moe_permute.to_physical(layer, topk_ids)
        return topk_weights, topk_ids, logical_ids

    def shared_in_combine_supported(self) -> bool:
        """Whether apply_monolithic takes the plain GMM path (the one
        apply_monolithic_shared extends) rather than a fused EP kernel."""
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        return not (
            self._use_adaptive_fused_moe
            or fused_moe_ep_supported(self)
            or enable_pipelined_collective_and_compute()
        )

    def prebuild_shared_rs(self, layer: RoutedExperts, armed, parts: int) -> None:
        """Build the ops `apply_monolithic_shared` takes with ``reduce_scatter``
        (the armed qar_reduce_scatter record ``armed``), outside a traced
        forward: the layer's current layout (stacked under the MK backbone),
        on bf16 rows and, where its op is built, on e4m3 rows."""
        layer = cast("TpuRoutedExperts", layer)
        assert self._tpu_activation_str is not None
        statics = dict(
            topk=layer.moe_config.experts_per_token,
            activation=self._tpu_activation_str,
            tp_dense=moe_tp_dense.active(layer),
            native_experts=moe_redundant.native_experts(layer),
            stacked=mkb_layout.ep_row(layer) is not None,
        )
        e4m3 = [False]
        if fused_moe_shared_e4m3_ready(use_ep=True, **statics):
            e4m3.append(True)
        for e4m3_rows in e4m3:
            prebuild_fused_moe_shared_rs_kernel(
                armed, parts=parts, e4m3_rows=e4m3_rows, **statics
            )

    def e4m3_rows_ready(self, layer: RoutedExperts, hidden_size: int) -> bool:
        """Whether `apply_monolithic_shared` hands e4m3 rows (or their int32
        words, TPU_MINIMAX_M3_SP_FFN_WORDS) as they are to the routed experts
        on a step `fused_moe_gmm.e4m3_lhs_step` admits: the e4m3-rows op
        prebuilt, expert parallelism, and `fused_moe_gmm._e4m3_lhs_applies`'
        layer conditions (native fp4 weights over unpadded hidden rows; this
        method has no biases and no rhs_quant_dtype). Reads dtypes and
        shapes only (a trace's graph inputs follow first use)."""
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        if activation_str is None or layer._experts_start is None:
            return False
        if not fused_moe_shared_e4m3_ready(
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=True,
            tp_dense=moe_tp_dense.active(layer),
            native_experts=moe_redundant.native_experts(layer),
            stacked=mkb_layout.ep_row(layer) is not None,
        ):
            return False
        w13, w2 = mkb_layout.ep_operands(layer)[:2]
        fp4 = torch.float4_e2m1fn_x2
        # K-major [..., K, N]: the contracting (hidden) dim is the second last.
        return w13.dtype == fp4 and w2.dtype == fp4 and w13.shape[-2] == hidden_size

    def apply_monolithic_shared(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor | None,
        shared_act: torch.Tensor,
        shared_w: torch.Tensor,
        shared_scale: torch.Tensor,
        rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        routing: tuple[torch.Tensor, torch.Tensor, bool] | None = None,
        reduce_scatter=None,
    ) -> torch.Tensor:
        """apply_monolithic's GMM path plus the shared expert's down
        projection, added inside the TensorCore combine where it runs
        (TPU_MINIMAX_M3_SHARED_IN_COMBINE).

        ``rows``: ``x``'s e4m3 rows and per-row f32 scales (an SP step's e4m3
        all-gather, TPU_MOE_SP_E4M3_LHS); the routed experts then take them
        instead of ``x`` (routing still reads ``x``). The rows may come as
        int32 words (TPU_MINIMAX_M3_SP_FFN_WORDS, with ``routing``: ``x``
        is then unread).

        ``routing``: `route_select`'s decision for x's rows, made elsewhere
        (TPU_MINIMAX_M3_SP_LOCAL_ROUTE); ``router_logits`` is then None.

        ``reduce_scatter``: as `fused_moe_gmm_shared`'s (TPU_MINIMAX_M3_COMBINE_RS,
        its op built by `prebuild_shared_rs`)."""
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None
        if routing is None:
            topk_weights, topk_ids = self._gmm_route(layer, x, router_logits)
        else:
            topk_weights, topk_ids, _ = self.route_physical(layer, *routing)
        tp_dense = moe_tp_dense.active(layer)
        native = moe_redundant.native_experts(layer)
        mkb_row = mkb_layout.ep_row(layer)
        if rows is not None and not fused_moe_shared_e4m3_ready(
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer._experts_start is not None,
            tp_dense=tp_dense,
            native_experts=native,
            stacked=mkb_row is not None,
        ):
            if rows[0].dtype == torch.int32:
                # Row words (TPU_MINIMAX_M3_SP_FFN_WORDS) have no bf16 x.
                raise RuntimeError(
                    "TPU_MINIMAX_M3_SP_FFN_WORDS: the e4m3-rows MoE op was not prebuilt"
                )
            logger.warning_once(
                "TPU_MOE_SP_E4M3_LHS: the e4m3-rows MoE op was not prebuilt; "
                "the routed experts take the bf16 rows"
            )
            rows = None
        row_kw = {} if rows is None else {"hidden_row_scale": rows[1]}
        if mkb_row is not None:
            # TPU_MINIMAX_M3_MK_BACKBONE: same operand order as apply_monolithic.
            w13, w2, s13, s2 = mkb_layout.ep_operands(layer)
            experts_start = layer._experts_start
            mkb_layer = mkb_layout.layer_operand(layer)
            return fused_moe_gmm_shared(
                hidden_states=x if rows is None else rows[0],
                w1=w13,
                w2=w2,
                w1_scale=s13,
                w2_scale=s2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                experts_start=experts_start,
                shared_act=shared_act,
                shared_w=shared_w,
                shared_scale=shared_scale,
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                tp_dense=(moe_tp_dense.operands(layer) if tp_dense else None),
                native_experts=native,
                layer=mkb_layer,
                reduce_scatter=reduce_scatter,
                **row_kw,
            )
        return fused_moe_gmm_shared(
            hidden_states=x if rows is None else rows[0],
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=layer._experts_start,
            shared_act=shared_act,
            shared_w=shared_w,
            shared_scale=shared_scale,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            # Same subgraph inputs as apply_monolithic's TP-dense op.
            tp_dense=(moe_tp_dense.operands(layer) if tp_dense else None),
            native_experts=native,
            reduce_scatter=reduce_scatter,
            **row_kw,
        )


_skip_padded_logged = False


def _log_skip_padded_once() -> None:
    global _skip_padded_logged
    if not _skip_padded_logged:
        _skip_padded_logged = True
        logger.info(
            "TPU_MOE_NVFP4_SKIP_PADDED=1: NVFP4 GMM MoE skips padded rows "
            "(zero routing weights)"
        )


class _NullInputQuantKernel:
    """Placeholder kernel so upstream create_weights' expose_input_quant_key
    is a no-op. TPU NVFP4 is W4A16: activations are not pre-quantized, so the
    layer advertises no input_quant_key."""

    @staticmethod
    def input_quant_key() -> str | None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, *args: Any, **kwargs: Any) -> bool:
        return True

    def __getattr__(self, name: str) -> Any:
        return None


@register_weight_loader_v2_supported_method
class VllmNvfp4LinearMethod(ModelOptLinearMethod):
    """NVFP4 dense-linear for TPU (W4A16).

    Reuses upstream create_weights for parameter registration; fuses the block
    and global scales in PyTorch and unpacks the weight to native fp4 (K-major)
    at load. apply runs the native-fp4 weight through `quantized_matmul_fp4` ->
    `gmm_v2`.
    """

    def __init__(
        self, quant_config: VllmNvfp4Config, linear_config: VllmQuantLinearConfig
    ):
        # Skip ModelOptLinearMethod.__init__ (it builds a GPU NVFP4 kernel
        # unavailable on TPU). create_weights only needs kernel.input_quant_key.
        self.quant_config = quant_config
        self.linear_config = linear_config
        self.group_size = quant_config.group_size
        # vLLM types this as an NvFp4LinearKernel; TPU installs a stand-in.
        # pyrefly: ignore[bad-assignment]
        self.kernel = _NullInputQuantKernel()
        self.wkey = KNvfp4Static()
        self.ctx = CkptCtx(group_size=self.group_size)
        self.akey = None
        self.fmt = getattr(modelopt_module, "_DROP_INPUT_SCALE", FormatScheme())
        self.input_dtype = torch.get_default_dtype()
        self.out_dtype = torch.get_default_dtype()
        self.marlin_input_dtype = None
        self.spec = QuantSpec(weight=kNvfp4Static, activation=None)

    def select_kernel(self, *args: Any, **kwargs: Any) -> Any:
        return _NullInputQuantKernel()

    def init_kernel(self, *args: Any, **kwargs: Any) -> Any:
        return _NullInputQuantKernel()

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        orig_init_nvfp4_modelopt = getattr(
            modelopt_module, "init_nvfp4_linear_kernel", None
        )
        orig_init_nvfp4_linear = getattr(
            linear_kernels, "init_nvfp4_linear_kernel", None
        )

        def null_factory(*args: Any, **kwargs: Any) -> Any:
            return _NullInputQuantKernel()

        try:
            if orig_init_nvfp4_modelopt is not None:
                # pyrefly: ignore[bad-assignment]
                modelopt_module.init_nvfp4_linear_kernel = null_factory
            if orig_init_nvfp4_linear is not None:
                # pyrefly: ignore[bad-assignment]
                linear_kernels.init_nvfp4_linear_kernel = null_factory
            ModelOptLinearMethod.create_weights(
                self,
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
        finally:
            if orig_init_nvfp4_modelopt is not None:
                # pyrefly: ignore[bad-assignment]
                modelopt_module.init_nvfp4_linear_kernel = orig_init_nvfp4_modelopt
            if orig_init_nvfp4_linear is not None:
                # pyrefly: ignore[bad-assignment]
                linear_kernels.init_nvfp4_linear_kernel = orig_init_nvfp4_linear

        self.kernel = _NullInputQuantKernel()

        # input_scale / weight_scale_2 are per-tensor (no output_dim); vLLM's
        # fused QKV/MergedColumn stacked loader cannot place the per-projection
        # scalars and asserts. Load them with a scalar filler (we collapse to a
        # single global scale in process_weights_after_loading anyway).
        def scalar_weight_loader(param, loaded_weight, *args, **kwargs):
            assert loaded_weight.numel() == 1
            param.data.fill_(loaded_weight.item())

        if not hasattr(layer, "input_scale"):
            layer.register_parameter(
                "input_scale",
                PerTensorScaleParameter(
                    data=torch.full((len(output_partition_sizes),), torch.nan),
                    weight_loader=scalar_weight_loader,
                ),
            )

        for name in ("input_scale", "weight_scale_2"):
            if hasattr(layer, name):
                getattr(layer, name).weight_loader = scalar_weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, LinearBase)
        layer = cast("TpuLinear", layer)
        # Fuse E4M3 block scale * FP32 per-tensor global -> FP32 block scale.
        # weight_scale_2 is the per-tensor global, replicated across the fused
        # output partitions; parallel q/k/v share one value. Assert agreement
        # and take it.
        global_scale = layer.weight_scale_2.data.flatten()
        assert bool((global_scale == global_scale[0]).all()), (
            "Fused NVFP4 projections must share one global scale."
        )
        global_scale = global_scale[0].to(torch.float32)
        weight_scale = (
            layer.weight_scale.data.to(torch.float32) * global_scale
        )  # [N, K/group]
        # gmm_v2 rhs scale layout for a single group: [1, num_blocks, 1, N].
        scale_4d = fresh_buffer(
            _to_kernel_scale(weight_scale).unsqueeze(0)
        )  # [1, K/group, 1, N]

        # Unpack to native fp4 in the kernel's K-major layout once at load (see
        # load_kmajor_fp4); the forward then runs native fp4 with no per-forward
        # unpack. [N, K/2] uint8 -> [K, N] torch.float4_e2m1fn_x2.
        weight = load_kmajor_fp4(fresh_buffer(layer.weight.data))

        for attr in ("weight_scale_2", "input_scale"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        replace_parameter(
            layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        replace_parameter(
            layer, "weight_scale", torch.nn.Parameter(scale_4d, requires_grad=False)
        )

        if layer.weight.device.type == "tpu":
            synchronize_tensors([layer.weight, layer.weight_scale])

        logger.info_once(
            "NVFP4 linear weights prepared (W4A16): "
            f"weight={list(layer.weight.shape)} ({layer.weight.dtype}), "
            f"scale={list(layer.weight_scale.shape)}, group_size={self.group_size}"
        )

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        layer = cast("TpuLinear", layer)
        out = quantized_matmul_fp4(x, layer.weight, layer.weight_scale)
        if bias is not None:
            out = out + bias
        return out

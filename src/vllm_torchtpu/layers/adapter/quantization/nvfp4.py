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

import importlib
import math
import zlib
from typing import TYPE_CHECKING, Any, cast

import torch
import vllm.model_executor.kernels.linear as linear_kernels
import vllm.model_executor.layers.quantization.modelopt as modelopt_module
from vllm.config import get_current_vllm_config_or_none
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
from vllm_torchtpu.layers.adapter import (
    expert_placement,
    moe_routing,
    ragged_a2a_moe,
    token_padding,
)
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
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
from vllm_torchtpu.layers.adapter.ragged_a2a_moe import (
    EXPERT_REPLICA_PLAN_ATTR,
    EXPERT_REPLICAS_ATTR,
    EXPERTS_START_ATTR,
    RaggedA2AArmOptions,
    RaggedA2ALayerInput,
    RaggedA2AOpSpec,
    admission_from_layer,
    arm_ragged_a2a,
    disarm_ragged_a2a,
    ragged_a2a_enabled,
    ragged_a2a_refusal_reason,
    ragged_a2a_should_skip_padded_tokens,
    ragged_a2a_supported,
    run_ragged_a2a_layer,
    supports_replica_balance,
)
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

# 10,000th prime: separates per-expert CPU PRNG seeds without short-period
# collisions across expert indices.
_DUMMY_EXPERT_SEED_STRIDE = 104729
# Packed uint8 stores two E2M1 FP4 nibbles [s e1 e0 m0 | s e1 e0 m0]:
# 0x88 = 0b1000_1000 keeps each nibble's sign bit and 0x11 = 0b0001_0001 sets
# exponent=0, mantissa=1 (+0.5 in E2M1), so (u8 & 0x88) | 0x11 gives +-0.5.
_DUMMY_FP4_SIGN_MASK = 0x88
_DUMMY_FP4_HALF_BITS = 0x11
_DUMMY_U8_HIGH = 256
_DUMMY_SCALE_STEP = 0.25
_DUMMY_SCALE_LEVELS = 4
_DUMMY_GLOBAL_MOD = 7
_DUMMY_GLOBAL_SPREAD = 0.1
# Fused scatter-combine MLP kernels require weight quantization blocks at least
# as wide as the active matrix column width (256 on TPU v6e and v7x; 128 floor
# on host-only CPU environments).
_MIN_REPLICA_NVFP4_BLOCK_SIZE = 128


def _min_replica_nvfp4_block_size() -> int:
    """Return the active chip's minimum NVFP4 requant block size for copy slots.

    Delegates to ``tpu_info.get_mxu_column_size`` so a live initialized TPU
    device takes precedence over ``TPU_ACCELERATOR_TYPE`` and host-only CPU
    environments keep the 128-column floor without initializing PJRT.

    Returns:
        Minimum NVFP4 requantization block size in elements.
    """
    # Deferred: tpu_info imports Pallas at module top.
    tpu_info = importlib.import_module("vllm_torchtpu.tpu_info")
    return int(tpu_info.get_mxu_column_size(default=_MIN_REPLICA_NVFP4_BLOCK_SIZE))


def _to_kernel_scale(scale_f32: torch.Tensor) -> torch.Tensor:
    """[*, out, num_blocks] fp32 -> [*, num_blocks, 1, out] fp32 (gmm_v2 rhs
    scale layout), as a fresh contiguous buffer."""
    s = scale_f32.transpose(-1, -2).contiguous()  # [*, num_blocks, out]
    return fresh_buffer(s.unsqueeze(-2))  # [*, num_blocks, 1, out]


def _compact_u8_scale(scale: torch.Tensor, name: str) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        return scale
    if scale.dtype == torch.float8_e4m3fn:
        return scale.view(torch.uint8)
    raise ValueError(
        f"Compact NVFP4 {name} requires torch.uint8 or "
        f"torch.float8_e4m3fn, got {scale.dtype}."
    )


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


def _prepare_moe_weights(layer, w13_scale_f, w2_scale_f, requant_block):
    """Prepare a candidate weight set without replacing checkpoint tensors."""
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    if requant_block:
        requant_block = int(requant_block)
        hidden, inter = w13.shape[-1] * 2, w2.shape[-1] * 2
        if hidden % requant_block == 0 and inter % requant_block == 0:
            w13, s13 = requant_load_kmajor_fp4(
                fresh_buffer(w13), w13_scale_f, requant_block
            )
            w2, s2 = requant_load_kmajor_fp4(
                fresh_buffer(w2), w2_scale_f, requant_block
            )
            return (w13, w2, s13, s2), f"FP4 (jax requant block-{requant_block})"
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

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> VllmNvfp4Config:
        quant_config = cast("VllmNvfp4Config", super().from_config(config))
        # Checkpoints exported through transformers also list every unquantized
        # module by full name in modules_to_not_convert.
        not_converted = config.get("modules_to_not_convert") or []
        quant_config.exclude_modules = list(
            dict.fromkeys([*quant_config.exclude_modules, *not_converted])
        )
        return quant_config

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
                    VllmUnquantizedConfig,
                )

                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            return VllmNvfp4LinearMethod(self, self.get_linear_config(layer))
        if isinstance(layer, RoutedExperts):
            if self.is_layer_excluded(prefix):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedConfig,
                )

                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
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
    _ragged_a2a_op_spec: RaggedA2AOpSpec | None = None
    supports_expert_replicas: bool = True
    # False for layers whose model calls gmm_v2 itself: an admitted fused EP op
    # would requantize the experts to its block size and never run.
    allow_fused_ep: bool = True
    # Opt-in 3D uint8 E4M3 block scales + separate FP32 global scales on W4A16 gmm_v2.
    # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/2765): make default
    # once existing NVFP4 models are parity-validated on the compact GMM path.
    _use_compact_u8_scales: bool = False
    _compact_u8_active: bool = False

    @property
    def min_replica_requant_block_size(self) -> int:
        """Minimum ``MOE_REQUANTIZE_BLOCK_SIZE`` required for NVFP4 copy slots."""
        return _min_replica_nvfp4_block_size()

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
            or ragged_a2a_supported(self)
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

    def _resolve_tpu_activation(self, layer) -> str:
        activation_str = super()._resolve_tpu_activation(layer)
        if activation_str == "swigluoai_uninterleave":
            # gmm_v2's `swigluoai` expects uninterleaved [gate; up] layout with
            # fixed (alpha=1.702, limit=7.0, beta=1.0). Upstream
            # ApplyMoEActivationConfig resolves unset alpha/beta to 1.0/0.0 and
            # requires an explicit clamp limit, so reject unset or other values.
            moe = layer.moe_config
            swiglu = (moe.swiglu_alpha, moe.swiglu_limit, moe.swiglu_beta)
            if swiglu != (1.702, 7.0, 1.0):
                raise NotImplementedError(
                    "TPU NVFP4 swigluoai_uninterleave requires "
                    f"(alpha, limit, beta)=(1.702, 7.0, 1.0), got {swiglu}."
                )
            return "swigluoai"
        if activation_str == "swigluoai":
            raise NotImplementedError(
                "NVFP4 MoE on TPU supports act_and_mul (silu/gelu) and "
                "swigluoai_uninterleave layouts; swigluoai (interleaved) is "
                "not implemented."
            )
        return activation_str

    def _seed_dummy_placed_weights(self, layer: TpuRoutedExperts) -> None:
        """Seed dummy NVFP4 weights per logical expert ID for placed copy slots.

        When ``load_format == 'dummy'`` and ``expert_placement`` places copy
        slots on ``layer``, each local slot draws from a CPU PRNG seeded solely
        by its logical checkpoint expert ID so every copy slot carries its
        primary's exact weights and scales across all EP ranks.

        Args:
            layer: RoutedExperts layer prior to scale fusion and FP4 unpack.
        """
        cfg = get_current_vllm_config_or_none()
        if cfg is None or cfg.load_config is None:
            return
        if cfg.load_config.load_format != "dummy":
            return
        applied = expert_placement.applied_layer_placement(layer)
        if applied is None:
            return
        placement, layer_idx, rank = applied
        if placement.copies_per_rank == 0:
            return
        ranks = placement.ranks(layer_idx)
        if ranks is None:
            return
        held = ranks[rank]
        model_seed = (
            int(cfg.model_config.seed)
            if cfg.model_config is not None and cfg.model_config.seed is not None
            else 0
        )
        base_seed = zlib.crc32(str(layer.layer_name).encode()) + model_seed
        generators = [
            torch.Generator(device="cpu").manual_seed(
                base_seed + int(expert_id) * _DUMMY_EXPERT_SEED_STRIDE
            )
            for expert_id in held
        ]
        for packed_param, scale_param, global_param in (
            (layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2),
            (layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2),
        ):
            packed = packed_param.data
            values = torch.stack(
                [
                    torch.randint(
                        0,
                        _DUMMY_U8_HIGH,
                        packed.shape[1:],
                        dtype=torch.uint8,
                        device="cpu",
                        generator=gen,
                    )
                    for gen in generators
                ]
            )
            values.bitwise_and_(_DUMMY_FP4_SIGN_MASK).bitwise_or_(_DUMMY_FP4_HALF_BITS)
            packed.copy_(values.to(packed.device))
            raw_scales = torch.stack(
                [
                    torch.randint(
                        1,
                        _DUMMY_SCALE_LEVELS + 1,
                        scale_param.shape[1:],
                        dtype=torch.int32,
                        device="cpu",
                        generator=gen,
                    ).to(torch.float32)
                    * _DUMMY_SCALE_STEP
                    for gen in generators
                ]
            )
            scales = (
                raw_scales.to(torch.float8_e4m3fn).view(torch.uint8)
                if scale_param.dtype == torch.uint8
                else raw_scales.to(scale_param.dtype)
            )
            scale_param.data.copy_(scales.to(scale_param.device))
            fan_in = packed.shape[-1] * 2
            base_global = 1.0 / math.sqrt(fan_in)
            global_vals = torch.stack(
                [
                    torch.full(
                        global_param.shape[1:],
                        base_global
                        * (1.0 + _DUMMY_GLOBAL_SPREAD * (int(eid) % _DUMMY_GLOBAL_MOD)),
                        dtype=global_param.dtype,
                        device="cpu",
                    )
                    for eid in held
                ]
            )
            global_param.data.copy_(global_vals.to(global_param.device))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not self.moe.has_bias, "TPU NVFP4 MoE does not support bias."
        assert self.moe.is_act_and_mul, (
            "TPU NVFP4 MoE expects gated (act_and_mul) experts with a "
            "[gate; up] w13 layout and a per-w1/w3 global scale [E, 2]."
        )
        self._use_adaptive_fused_moe = (
            self.allow_fused_ep and envs.MOE_FUSED_EP_KERNEL_IMPL == "adaptive"
        )
        activation_str = self._set_tpu_activation(layer)
        self._seed_dummy_placed_weights(layer)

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
        elif self.allow_fused_ep:
            op, requant_block = _prebuild_w4a8(layer, activation_str, configured_block)
        else:
            op, requant_block = None, configured_block

        w13_scale = layer.w13_weight_scale.data  # [E, 2I, H/group] e4m3
        g13 = layer.w13_weight_scale_2.data.to(torch.float32)  # [E, 2]
        w2_scale = layer.w2_weight_scale.data  # [E, H, I/group] e4m3
        g2 = layer.w2_weight_scale_2.data.to(torch.float32)  # [E]
        half = w13_scale.shape[1] // 2

        use_compact_u8 = (
            self._use_compact_u8_scales and op is None and not requant_block
        )
        self._compact_u8_active = use_compact_u8
        if use_compact_u8:
            w13_u8 = _compact_u8_scale(w13_scale, "w13_weight_scale")
            w2_u8 = _compact_u8_scale(w2_scale, "w2_weight_scale")
            w13 = load_kmajor_fp4(fresh_buffer(layer.w13_weight.data))
            w2 = load_kmajor_fp4(fresh_buffer(layer.w2_weight.data))
            w13_scale_out = fresh_buffer(w13_u8.transpose(-1, -2).contiguous())
            w2_scale_out = fresh_buffer(w2_u8.transpose(-1, -2).contiguous())
            g13_gate = g13[:, 0:1].unsqueeze(-1).expand(-1, 1, half)
            g13_up = g13[:, 1:2].unsqueeze(-1).expand(-1, 1, half)
            w13_global_scale = fresh_buffer(
                torch.cat([g13_gate, g13_up], dim=-1).contiguous()
            )
            w2_global_scale = fresh_buffer(
                g2.view(-1, 1, 1).expand(-1, 1, w2_scale.shape[1]).contiguous()
            )
            mode = "FP4 (compact-u8 block-16)"
        else:
            # --- fuse E4M3 block scale * FP32 per-tensor global -> FP32 block scale.
            # w13: global is [E, 2] (separate w1/w3 per-tensor scales); apply to the
            # gate (first half) and up (second half) output rows respectively.
            w13_fp8 = (
                w13_scale.view(torch.float8_e4m3fn)
                if w13_scale.dtype == torch.uint8
                else w13_scale
            )
            w2_fp8 = (
                w2_scale.view(torch.float8_e4m3fn)
                if w2_scale.dtype == torch.uint8
                else w2_scale
            )
            s_gate = w13_fp8[:, :half, :].to(torch.float32) * g13[:, 0].view(-1, 1, 1)
            s_up = w13_fp8[:, half:, :].to(torch.float32) * g13[:, 1].view(-1, 1, 1)
            w13_scale_f = torch.cat([s_gate, s_up], dim=1)  # [E, 2I, H/group] fp32
            w2_scale_f = w2_fp8.to(torch.float32) * g2.view(-1, 1, 1)
            weights, mode = _prepare_moe_weights(
                layer, w13_scale_f, w2_scale_f, requant_block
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
                    "NVFP4 fused EP prepared weights violate the admitted layout: "
                    f"{reason}"
                )
            w13, w2, w13_scale_out, w2_scale_out = weights
            w13_global_scale = None
            w2_global_scale = None

        for attr in (
            "w13_weight_scale_2",
            "w2_weight_scale_2",
            "w13_input_scale",
            "w2_input_scale",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)

        # Install only the admitted W4A8 candidate or the GMM recipe.
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale_out, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale_out, requires_grad=False)
        w13_gs_param: torch.nn.Parameter | None = None
        w2_gs_param: torch.nn.Parameter | None = None
        if w13_global_scale is not None and w2_global_scale is not None:
            w13_gs_param = torch.nn.Parameter(w13_global_scale, requires_grad=False)
            w2_gs_param = torch.nn.Parameter(w2_global_scale, requires_grad=False)
            layer.w13_global_scale = w13_gs_param
            layer.w2_global_scale = w2_gs_param

        if layer.w13_weight.device.type == "tpu":
            sync_list = [
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
            ]
            if w13_gs_param is not None and w2_gs_param is not None:
                sync_list.extend([w13_gs_param, w2_gs_param])
            synchronize_tensors(sync_list)

        w13_s = layer.w13_weight_scale
        w2_s = layer.w2_weight_scale
        logger.info_once(
            f"NVFP4 MoE weights prepared ({mode}): "
            f"w13={list(layer.w13_weight.shape)} ({layer.w13_weight.dtype}), "
            f"w2={list(layer.w2_weight.shape)} ({layer.w2_weight.dtype}), "
            f"w13_scale={list(w13_s.shape)} ({w13_s.dtype}), "
            f"w2_scale={list(w2_s.shape)} ({w2_s.dtype}), "
            f"group_size={self.group_size}"
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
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
        self._arm_ragged_a2a(
            layer,
            activation_str,
            served_by_other_kernel=(
                op is not None
                or adaptive_moe.adaptive_fused_moe_supported(self)
                or use_compact_u8
            ),
        )
        if not self._use_adaptive_fused_moe and not ragged_a2a_supported(self):
            prebuild_fused_moe_kernel(
                topk_weights_float32=self._tpu_topk_weights_float32,
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                use_ep=layer.moe_config.moe_parallel_config.use_ep,
                has_global_scale=use_compact_u8,
            )

    @staticmethod
    def _attach_replica_buffers(
        layer: TpuRoutedExperts,
        applied: tuple[expert_placement.Placement, int, int] | None,
    ) -> tuple[bool, bool, int]:
        """Register replica metadata buffers on ``layer`` for Ragged A2A.

        Args:
            layer: RoutedExperts module whose weights were prepared.
            applied: Result of ``expert_placement.applied_layer_placement``, or None.

        Returns:
            Tuple ``(has_replicas, balanced, copies_per_rank)``.
        """
        if applied is None or applied[0].copies_per_rank == 0:
            layer.register_buffer(EXPERT_REPLICAS_ATTR, None, persistent=False)
            layer.register_buffer(EXPERT_REPLICA_PLAN_ATTR, None, persistent=False)
            return False, False, 0

        placement, layer_idx, ep_rank = applied
        copies = placement.copies_per_rank
        device = layer.w13_weight.device
        # Physical slot offsets include trailing copy slots per EP rank.
        layer.register_buffer(
            EXPERTS_START_ATTR,
            torch.tensor(
                ep_rank * placement.slots_per_rank,
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
        replicas_tensor = torch.from_numpy(placement.replica_slots_array(layer_idx)).to(
            device
        )
        plan_tensor: torch.Tensor | None = None
        can_balance = supports_replica_balance(
            topk=layer.moe_config.experts_per_token,
            slots_per_rank=placement.slots_per_rank,
        )
        if can_balance:
            refusal = placement.replica_plan_refusal_reason(layer_idx)
            if refusal is not None:
                logger.warning_once(
                    "Disabling per-step replica balancing for %s; falling back "
                    "to static replica routing: %s",
                    layer.layer_name,
                    refusal,
                )
            else:
                plan_tensor = torch.from_numpy(
                    placement.replica_plan_for_layer(layer_idx)
                ).to(device)
        else:
            mesh = ragged_a2a_moe.get_dp_tp_mesh()
            dp_size = int(mesh.shape[ragged_a2a_moe.DP_AXIS])
            tp_size = int(mesh.shape[ragged_a2a_moe.TP_AXIS])
            logger.warning_once(
                "Disabling per-step replica balancing for %s (dp=%d tp=%d "
                "topk=%d slots_per_rank=%d); falling back to static replica "
                "routing.",
                layer.layer_name,
                dp_size,
                tp_size,
                layer.moe_config.experts_per_token,
                placement.slots_per_rank,
            )
        layer.register_buffer(EXPERT_REPLICAS_ATTR, replicas_tensor, persistent=False)
        layer.register_buffer(EXPERT_REPLICA_PLAN_ATTR, plan_tensor, persistent=False)
        return True, plan_tensor is not None, copies

    def _arm_ragged_a2a(
        self,
        layer: TpuRoutedExperts,
        activation_str: str,
        *,
        served_by_other_kernel: bool,
    ) -> None:
        """Arm Ragged A2A and owner combine for ``layer`` when all guards pass."""
        applied = expert_placement.applied_layer_placement(layer)
        copies = applied[0].copies_per_rank if applied is not None else 0
        if not ragged_a2a_enabled():
            disarm_ragged_a2a(self, layer)
            if copies > 0:
                expert_placement.require_ragged_a2a_for_copies(layer.layer_name, copies)
            return
        admission = admission_from_layer(
            layer,
            has_bias=self.moe.has_bias,
            topk_weights_float32=self._tpu_topk_weights_float32,
            allow_fused_ep=self.allow_fused_ep,
            served_by_other_kernel=served_by_other_kernel or self._compact_u8_active,
        )
        reason = ragged_a2a_refusal_reason(layer, admission)
        if reason is not None:
            disarm_ragged_a2a(self, layer)
            if copies > 0:
                msg = (
                    f"expert placement: {layer.layer_name} configures {copies} "
                    "copy slot(s) per rank, but Ragged A2A cannot arm for this "
                    f"layer ({reason})"
                )
                raise ValueError(msg)
            logger.warning_once(
                "Ragged A2A not armed for layer=%s (%s); staying on standard path.",
                getattr(layer, "layer_name", "<unnamed>"),
                reason,
            )
            return
        disarm_ragged_a2a(self, layer)
        has_replicas, balanced, resolved_copies = self._attach_replica_buffers(
            layer, applied
        )
        arm_ragged_a2a(
            self,
            layer,
            activation_str,
            admission,
            RaggedA2AArmOptions(
                scaled=True,
                replicas=has_replicas,
                balanced=balanced,
                copies_per_rank=resolved_copies,
            ),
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
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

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
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )
        if ragged_a2a_supported(self):
            if ragged_a2a_should_skip_padded_tokens(self):
                topk_ids, topk_weights = token_padding.drop_padded_routes(
                    topk_ids,
                    topk_weights,
                    is_local_tensor=True,
                    is_sequence_parallel=layer.moe_config.is_sequence_parallel,
                )
            return run_ragged_a2a_layer(
                self,
                layer,
                RaggedA2ALayerInput(
                    hidden_states=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation_str,
                    scaled=True,
                ),
            )
        kwargs: dict[str, Any] = {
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
        }
        if self._compact_u8_active:
            kwargs["w1_global_scale"] = layer.w13_global_scale
            kwargs["w2_global_scale"] = layer.w2_global_scale
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        return fused_moe_gmm(**kwargs)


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

        # Upstream KNvfp4Static and _DROP_INPUT_SCALE register weight_scale_2
        # and input_scale as PerTensorScaleParameter using weight_loader_v2,
        # which places each fused shard's scalar into its own slot.
        if not hasattr(layer, "input_scale"):
            layer.register_parameter(
                "input_scale",
                PerTensorScaleParameter(
                    data=torch.full((len(output_partition_sizes),), torch.nan),
                    weight_loader=extra_weight_attrs.get("weight_loader"),
                ),
            )

        # Upstream allocates weight_scale_2 uninitialized. NaN marks a shard
        # whose global scale the checkpoint never supplied.
        if hasattr(layer, "weight_scale_2"):
            layer.weight_scale_2.data.fill_(float("nan"))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, LinearBase)
        layer = cast("TpuLinear", layer)
        # Fuse E4M3 block scale * FP32 per-tensor global -> FP32 block scale.
        # weight_scale_2 has one global scale per fused shard. The kernel takes
        # one FP32 scale per block, so each shard's rows are scaled by that
        # shard's own global scale and the shards need not agree.
        global_scale = layer.weight_scale_2.data.flatten().to(torch.float32)
        if bool(torch.isnan(global_scale).any()):
            raise ValueError(
                f"NVFP4 weight_scale_2 was not loaded for every shard of "
                f"{type(layer).__name__} ({global_scale.numel()} shards)."
            )
        weight_scale = layer.weight_scale.data.to(torch.float32)  # [N, K/group]
        if global_scale.numel() == 1:
            weight_scale = weight_scale * global_scale
        else:
            shard_rows = layer.logical_widths
            assert len(shard_rows) == global_scale.numel(), (
                f"{global_scale.numel()} global scales for "
                f"{len(shard_rows)} output partitions"
            )
            assert sum(shard_rows) == weight_scale.shape[0], (
                f"logical widths {shard_rows} do not cover "
                f"{weight_scale.shape[0]} weight rows"
            )
            row_scale = (
                global_scale.cpu()
                .repeat_interleave(torch.tensor(shard_rows, device="cpu"))
                .unsqueeze(1)
                .to(weight_scale.device)
            )  # [N, 1]
            weight_scale = weight_scale * row_scale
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

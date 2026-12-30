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
"""TPU W4A16/W4A8 MoE implementation for Compressed Tensors.

Supports both W4A16 and W4A8 quantization schemes where weights are packed in
INT4 format (routed here via ``compressed_tensors_moe._is_int4_w4aN``).
"""

import ctypes
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
    CompressedTensorsWNA16MoEMethod,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    load_kmajor_fp4,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization import fp4_moe_requant
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
    get_cpu_weight_loader_hook,
    release_memory_to_os,
    requantize_int4_to_fp4_weights,
    requantize_int4_weights,
)
from vllm_torchtpu.layers.adapter.routing_moe import (
    ROUTING_MOE_OP_ATTR,
    check_routing_moe_supported,
    prebuild_routing_moe,
    routing_moe,
    routing_moe_supported,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
        StagedParameter,
    )
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts


def _repack_int4_to_fp4_carrier(
    w_packed_s4: torch.Tensor,
    target_device: torch.device,
) -> torch.Tensor:
    """Bit-repacks [E, N, K/8] signed-nibble int32 to [E, K, N/2] float4_e2m1fn_x2."""
    num_experts, n_dim, k_div_8 = w_packed_s4.shape
    if n_dim % 2 != 0:
        raise ValueError(
            f"routing_moe INT4 carrier packing requires even N dim, got {n_dim}."
        )
    w_u8 = w_packed_s4.contiguous().view(torch.uint8)
    if target_device.type == "cpu":
        nibbles = torch.stack([w_u8 & 0x0F, (w_u8 >> 4) & 0x0F], dim=-1).reshape(
            num_experts, n_dim, k_div_8 * 8
        )
        nibbles_kn = nibbles.transpose(1, 2).contiguous()
        return (
            ((nibbles_kn[..., 0::2] & 0x0F) | ((nibbles_kn[..., 1::2] & 0x0F) << 4))
            .contiguous()
            .view(torch.float4_e2m1fn_x2)
        )
    w_dev = (
        fresh_buffer(w_u8) if w_u8.device == target_device else w_u8.to(target_device)
    )
    return load_kmajor_fp4(w_dev)


def _format_routing_moe_scale(
    scale_raw: torch.Tensor, target_device: torch.device
) -> torch.Tensor:
    """Transposes [E, N, K/G] group scales to [E, K/G, 1, N] float32 for routing_moe."""
    return fresh_buffer(
        scale_raw.transpose(1, 2)
        .unsqueeze(2)
        .contiguous()
        .to(dtype=torch.float32, device=target_device)
    )


class VllmCompressedTensorsW4ANInt4MoEMethod(
    TpuMoEActivationMixin, CompressedTensorsWNA16MoEMethod
):
    """TPU compressed-tensors packed-weight W4 MoE implementation."""

    _PACKED_WEIGHT_NAMES = (
        "w13_weight_packed",
        "w2_weight_packed",
    )

    _INT4_SIGN_XOR = ctypes.c_int32(0x88888888).value
    _use_routing_moe_layout: bool = False

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs | None,
        moe: FusedMoEConfig,
        layer_name: str | None = None,
    ):
        # Skip CompressedTensorsWNA16MoEMethod.__init__ (GPU backend assertion)
        FusedMoEMethodBase.__init__(self, moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.num_bits = int(getattr(weight_quant, "num_bits", 4))
        # vLLM types packed_factor as Fraction; the TPU kernel uses an int.
        # pyrefly: ignore[bad-assignment]
        self.packed_factor = 32 // self.num_bits
        self.strategy = getattr(weight_quant, "strategy", "group")
        self.symmetric = bool(getattr(weight_quant, "symmetric", True))
        self.actorder = getattr(weight_quant, "actorder", None)
        group_size = getattr(weight_quant, "group_size", None)
        self.group_size = -1 if group_size is None else int(group_size)
        self.is_transposed = True

        # State the skipped upstream __init__ would have produced by selecting
        # a GPU/CPU WNA16 backend. The TPU path runs its own GMM kernel and has
        # no upstream backend, but several inherited members
        # (get_fused_moe_quant_config, supports_eplb, _setup_kernel,
        # process_weights_after_loading, ...) read these unconditionally.
        # Leaving them unset surfaces as
        #   AttributeError: ... has no attribute 'wna16_backend'
        # as soon as vLLM calls any inherited hook we do not override (seen
        # with Kimi-K2.x on vLLM 0.29, whose MoERunner calls
        # get_fused_moe_quant_config on the first forward).
        # vLLM types wna16_backend and experts_cls as non-optional because the
        # upstream __init__ always picks a GPU/CPU backend; TPU uses neither.
        # pyrefly: ignore[bad-assignment]
        self.wna16_backend = None
        # pyrefly: ignore[bad-assignment]
        self.experts_cls = None
        self.is_marlin = False
        self.input_dtype = torch.bfloat16
        self.moe_kernel = None

    def enable_routing_moe_weight_carrier(self) -> None:
        self._use_routing_moe_layout = True

    @property
    def routing_moe_scale_ndim(self) -> int | None:
        return 4

    @property
    def routing_moe_weight_quant_dtype(self) -> str | None:
        return "int4" if self._use_routing_moe_layout else None

    @property
    def routing_moe_acc_dtype(self) -> str | None:
        return "float32" if self._use_routing_moe_layout else None

    @property
    def is_monolithic(self) -> bool:
        return True

    # The TPU path has no upstream MoE backend that could rebalance experts.
    # RoutedExperts.__init__ asks this when EPLB is enabled.
    @property
    def supports_eplb(self) -> bool:
        return False

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        # vLLM 0.29's MoERunner._forward_impl calls
        # RoutedExperts._ensure_moe_quant_config_init -> this hook on the first
        # forward. The inherited version keys on self.wna16_backend to pick a
        # Humming vs. WNA16 config for an upstream modular kernel. The
        # monolithic TPU path consumes no FusedMoEQuantConfig (apply_monolithic
        # passes the packed weights and scales straight to fused_moe_gmm), so
        # mirror the other TPU MoE methods (fp8, nvfp4) and report none.
        return None

    @property
    def supports_internal_mk(self) -> bool:
        return enable_pipelined_collective_and_compute() or routing_moe_supported(self)

    @staticmethod
    def _loaded_data(parameter: torch.nn.Parameter) -> torch.Tensor:
        """Return checkpoint scratch data or an already-materialized weight."""
        scratch = getattr(parameter, "_cpu_scratch", None)
        return parameter.data if scratch is None else scratch.data

    def _validate_w4a16_scheme(self) -> None:
        scheme = self.weight_quant

        num_bits = int(scheme.num_bits)
        quant_type = getattr(scheme, "type", None)
        if quant_type is None or "int" not in str(quant_type).lower() or num_bits != 4:
            raise NotImplementedError(
                "TPU W4A16 MoE supports integer INT4 weights only; "
                f"received quantization type {quant_type!r}. num_bits {num_bits}"
            )

        if not bool(getattr(scheme, "symmetric", False)):
            raise NotImplementedError(
                "TPU W4A16 MoE currently supports symmetric INT4 only."
            )

    def _validate_int32_weight_carriers(self, layer: torch.nn.Module) -> None:
        for param_name in self._PACKED_WEIGHT_NAMES:
            if not hasattr(layer, param_name):
                raise ValueError(f"Missing required W4A16 parameter: {param_name}.")

            param = getattr(layer, param_name)

            if param.dtype != torch.int32:
                raise NotImplementedError(
                    "TPU W4A16 MoE requires INT4 weights packed in INT32; "
                    f"{param_name} has dtype {param.dtype}."
                )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Bypass upstream create weights method as well
        # to prevent upfront TPU HBM pre-allocation during weight creation,
        # which leads to OOM during weight loading from GCS Streamer/HF without EP
        layer = cast("TpuRoutedExperts", layer)
        self._validate_w4a16_scheme()

        if self.strategy == "channel":
            num_groups_w2 = num_groups_w13 = 1
        else:
            if self.group_size is None or self.group_size <= 0:
                raise ValueError(f"Invalid group_size for W4A16 MoE: {self.group_size}")
            if (
                hidden_size % self.group_size != 0
                or intermediate_size_per_partition % self.group_size != 0
            ):
                raise ValueError(
                    f"hidden_size ({hidden_size}) and intermediate_size_per_partition "
                    f"({intermediate_size_per_partition}) must be divisible by "
                    f"group_size ({self.group_size})"
                )
            num_groups_w13 = hidden_size // self.group_size
            num_groups_w2 = intermediate_size_per_partition // self.group_size

        layer.num_groups_w13 = num_groups_w13
        layer.num_groups_w2 = num_groups_w2

        orig_loader = extra_weight_attrs.get("weight_loader")

        # Inject our optimized TPU CPU weight loader hook
        extra_weight_attrs["weight_loader"] = get_cpu_weight_loader_hook(
            layer, orig_loader, self.moe.tp_size, self.moe.tp_rank
        )

        extra_weight_attrs.update(
            {"is_transposed": self.is_transposed, "quant_method": self.strategy}
        )

        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        w13_shape = (
            num_experts,
            hidden_size // self.packed_factor,
            w13_shards * intermediate_size_per_partition,
        )
        w2_shape = (
            num_experts,
            intermediate_size_per_partition // self.packed_factor,
            hidden_size,
        )
        w13_scale_shape = (
            num_experts,
            num_groups_w13,
            w13_shards * intermediate_size_per_partition,
        )
        w2_scale_shape = (num_experts, num_groups_w2, hidden_size)

        for name, shape, dtype in [
            ("w13_weight_packed", w13_shape, torch.int32),
            ("w2_weight_packed", w2_shape, torch.int32),
            ("w13_weight_scale", w13_scale_shape, params_dtype),
            ("w2_weight_scale", w2_scale_shape, params_dtype),
        ]:
            param = cast(
                "StagedParameter",
                torch.nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False),
            )
            param._orig_shape = shape
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs)

        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)

        self._validate_int32_weight_carriers(layer)

    def _process_single_weight_pair(
        self,
        packed_param: torch.nn.Parameter,
        scale_param: torch.nn.Parameter,
        requant_block: int | None,
        in_group_size: int | None,
        target_dtype: jax.typing.DTypeLike,
    ) -> None:
        target_device = packed_param.device
        w_raw = self._loaded_data(packed_param).to(target_device)
        # The loader keeps the checkpoint dtype of the scales for the
        # routing_moe layout; this layout stores them in the parameter's dtype.
        s_raw = self._loaded_data(scale_param).to(scale_param.dtype).to(target_device)

        if hasattr(packed_param, "_cpu_scratch"):
            delattr(packed_param, "_cpu_scratch")
        if hasattr(scale_param, "_cpu_scratch"):
            delattr(scale_param, "_cpu_scratch")

        if target_dtype == jnp.float4_e2m1fn:
            block = requant_block or in_group_size or 64
            w_raw, s_raw = requantize_int4_to_fp4_weights(
                w_raw,
                s_raw,
                block,
                in_group_size=in_group_size or block,
            )
            w_out = w_raw.transpose(-2, -1).contiguous() if w_raw.dim() >= 2 else w_raw
            s_out = s_raw.transpose(-2, -1).contiguous() if s_raw.dim() >= 2 else s_raw
        else:
            # 1. Optional Block-Wise Requantization (100% on TPU)
            if requant_block is not None and in_group_size is not None:
                w_raw, s_raw = requantize_int4_weights(
                    w_raw,
                    s_raw,
                    requant_block,
                    in_group_size=in_group_size,
                )

            # 2. Standard W4A16 Layout & Sign Preparation (Common to All Paths)
            w_raw.bitwise_xor_(self._INT4_SIGN_XOR)
            w_out = w_raw.transpose(-2, -1).contiguous() if w_raw.dim() >= 2 else w_raw
            s_out = s_raw.transpose(-2, -1).contiguous() if s_raw.dim() >= 2 else s_raw

        packed_param.data = w_out
        scale_param.data = s_out

        del w_raw, s_raw, w_out, s_out

    def _process_routing_moe_weights(
        self, layer: "TpuRoutedExperts", *, via_env: bool
    ) -> str:
        """Repacks pre-quantized INT4 weights into Tokamax routing_moe layout.

        via_env says whether TPU_USE_ROUTING_MOE picked this layout. A model
        can pick it too, whatever the knob says, so the messages name the knob
        only when it did the picking.
        """
        if fp4 := fp4_moe_requant.resolve_fp4_dtype(envs.MOE_REQUANTIZE_WEIGHT_DTYPE):
            if via_env:
                fp4_moe_requant.refuse_routing_moe(fp4[0])
            raise ValueError(
                f"routing_moe does not support MOE_REQUANTIZE_WEIGHT_DTYPE={fp4[0]} "
                "on pre-quantized compressed-tensors INT4 experts; unset "
                "MOE_REQUANTIZE_WEIGHT_DTYPE."
            )
        if envs.MOE_REQUANTIZE_BLOCK_SIZE is not None:
            logger.warning_once(
                "%s ignores MOE_REQUANTIZE_BLOCK_SIZE=%s for pre-quantized "
                "compressed-tensors INT4 weights.",
                "TPU_USE_ROUTING_MOE" if via_env else "routing_moe",
                envs.MOE_REQUANTIZE_BLOCK_SIZE,
            )
        if not self.moe.is_act_and_mul:
            raise NotImplementedError(
                "routing_moe INT4 packing requires fused gate/up (is_act_and_mul=True)."
            )
        activation_str = self._set_tpu_activation(layer)
        if activation_str == "swigluoai":
            raise NotImplementedError(
                "routing_moe INT4 packing does not support interleaved swigluoai."
            )
        target_device = layer.w13_weight_packed.device

        w13_s4 = self._loaded_data(layer.w13_weight_packed)
        s13_raw = self._loaded_data(layer.w13_weight_scale)
        w2_s4 = self._loaded_data(layer.w2_weight_packed)
        s2_raw = self._loaded_data(layer.w2_weight_scale)

        for p in (
            layer.w13_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_packed,
            layer.w2_weight_scale,
        ):
            if hasattr(p, "_cpu_scratch"):
                delattr(p, "_cpu_scratch")

        # Offset-8 nibbles -> 2's-complement signed INT4.
        w13_s4.bitwise_xor_(self._INT4_SIGN_XOR)
        w2_s4.bitwise_xor_(self._INT4_SIGN_XOR)

        w13_carrier = _repack_int4_to_fp4_carrier(w13_s4, target_device)
        del w13_s4
        w13_scale = _format_routing_moe_scale(s13_raw, target_device)
        del s13_raw
        if target_device.type == "tpu":
            synchronize_tensors([w13_carrier, w13_scale])

        w2_carrier = _repack_int4_to_fp4_carrier(w2_s4, target_device)
        del w2_s4
        w2_scale = _format_routing_moe_scale(s2_raw, target_device)
        del s2_raw

        for old_attr in (
            "w13_weight_packed",
            "w2_weight_packed",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_shape",
            "w2_weight_shape",
        ):
            if hasattr(layer, old_attr):
                delattr(layer, old_attr)

        layer.w13_weight = torch.nn.Parameter(w13_carrier, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_carrier, requires_grad=False)
        layer.w13_weight_scale_inv = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(w2_scale, requires_grad=False)
        layer.w13_bias = None
        layer.w2_bias = None

        if target_device.type == "tpu":
            synchronize_tensors([layer.w2_weight, layer.w2_weight_scale_inv])
        release_memory_to_os()
        return activation_str

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process W4 MoE weights after loading."""
        layer = cast("TpuRoutedExperts", layer)
        self._validate_w4a16_scheme()
        self._validate_int32_weight_carriers(layer)

        if self._use_routing_moe_layout:
            self._process_routing_moe_weights(layer, via_env=False)
            return

        if envs.TPU_USE_ROUTING_MOE:
            check_routing_moe_supported(layer)
            moe_routing.validate_linear_ep_placement(layer)
            self.enable_routing_moe_weight_carrier()
            activation_str = self._process_routing_moe_weights(layer, via_env=True)
            setattr(
                self,
                ROUTING_MOE_OP_ATTR,
                prebuild_routing_moe(
                    layer,
                    activation=activation_str,
                    weight_quant_dtype=self.routing_moe_weight_quant_dtype,
                    acc_dtype=self.routing_moe_acc_dtype,
                ),
            )
            return

        in_group_size = getattr(self.weight_quant, "group_size", None)
        in_group_size = int(in_group_size) if in_group_size is not None else None

        requant_block = envs.MOE_REQUANTIZE_BLOCK_SIZE
        requant_block = (
            int(requant_block)
            if (requant_block is not None and in_group_size is not None)
            else None
        )

        if fp4_moe_requant.resolve_fp4_dtype(envs.MOE_REQUANTIZE_WEIGHT_DTYPE):
            layer._rhs_quant_dtype = jnp.float4_e2m1fn
        else:
            layer._rhs_quant_dtype = jnp.int4

        # 1. Process both projection pairs (w13 gate/up and w2 down)
        for packed, scale in [
            (layer.w13_weight_packed, layer.w13_weight_scale),
            (layer.w2_weight_packed, layer.w2_weight_scale),
        ]:
            self._process_single_weight_pair(
                packed,
                scale,
                requant_block,
                in_group_size,
                layer._rhs_quant_dtype,
            )

        # 2. Alias primary weight if the layer defines a .weight attribute
        if hasattr(layer, "weight"):
            layer.weight = layer.w13_weight_packed
        layer.w13_bias = None
        layer.w2_bias = None

        release_memory_to_os()

        activation_str = self._set_tpu_activation(layer)
        moe_routing.register_experts_start_buffer(
            layer, device=layer.w13_weight_packed.device
        )
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
            rhs_quant_dtype=layer._rhs_quant_dtype,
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

        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        if routing_moe_supported(self):
            topk_weights, topk_ids = moe_routing.route(
                layer,
                x,
                router_logits,
                input_ids=input_ids,
                topk_weights_float32=self._tpu_topk_weights_float32,
            )
            return routing_moe(self, layer, x, topk_weights, topk_ids)
        if self._use_routing_moe_layout:
            raise RuntimeError(
                "Weights were packed for an external routing_moe caller; "
                "apply_monolithic is not supported in this mode."
            )

        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )

        kwargs = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight_packed,
            "w2": layer.w2_weight_packed,
            "w1_scale": layer.w13_weight_scale,
            "w2_scale": layer.w2_weight_scale,
            "w1_bias": None,
            "w2_bias": None,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "rhs_quant_dtype": getattr(layer, "_rhs_quant_dtype", jnp.int4),
        }
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        return fused_moe_gmm(**kwargs)

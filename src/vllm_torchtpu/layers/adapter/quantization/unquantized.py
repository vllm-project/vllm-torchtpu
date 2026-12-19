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
TPU-native unquantized (bfloat16/float16) support for vLLM.

This module provides TPU-compatible implementations for unquantized models
like Qwen3-Coder. It bypasses vLLM's default `torch_xla`-based TPU path
and uses our native TorchTPU + Pallas kernels.

== Supported Models ==
- Qwen3-Coder-30B-A3B (unquantized MoE)
- Any MoE model without quantization

== Key Classes ==
- VllmUnquantizedConfig: Quantization config for unquantized models
- VllmUnquantizedFusedMoEMethod: MoE forward pass using GMM kernel
- VllmUnquantizedLinearMethod: Linear layer using standard matmul

== Execution Flow ==
1. vLLM loads model with quantization=None (unquantized)
2. get_tpu_quantization_config() returns VllmUnquantizedConfig
3. For RoutedExperts layers, VllmUnquantizedFusedMoEMethod.apply() is called
4. apply() routes to our TPU Pallas local-topk MoE kernels
"""

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import replace_parameter

import vllm_torchtpu.envs as envs
from vllm_torchtpu import decode_switches
from vllm_torchtpu.layers.adapter import moe_routing, moe_skip_policy, token_padding
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    should_quantize_on_load,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
    VllmFp8MoEMethodTPU,
)
from vllm_torchtpu.layers.adapter.ragged_a2a_moe import (
    OWNER_SHARED_OUTPUT_ATTR,
    PLACED_ATTR,
    admit_ragged_a2a,
    prebuild_ragged_a2a_moe,
    ragged_a2a_enabled,
    ragged_a2a_fused_moe_gmm,
    ragged_a2a_supported,
)
from vllm_torchtpu.layers.core.quant_methods import UNQUANTIZED, get_tpu_quant_method
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)


class VllmUnquantizedLinearMethod(UnquantizedLinearMethod):
    """Dense linear on the canonical (k, n) weight layout.

    vLLM's stock `UnquantizedLinearMethod` runs `F.linear(x, W)` with `W`
    stored `[n_out, n_in]`, i.e. `(m, k) @ (n, k).T`. The transposed
    contraction is inefficient on TPU, so the weight is transposed once after
    loading and the forward pass becomes a plain `(m, k) @ (k, n)` matmul.
    This matches the layout the FP8 dense path and the MoE GMM kernels already
    use.

    `create_weights` is inherited unchanged on purpose: vLLM's loaders slice
    `[n_out, n_in]` using the parameter's `input_dim=1` / `output_dim=0`
    attributes to shard across TP ranks, so the transpose has to happen after
    loading rather than at creation.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer = cast("TpuLinear", layer)
        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
            # A consumer reads this weight raw and expects [n_out, n_in];
            # `apply` below falls back to the stock contraction.
            return
        if getattr(layer, WEIGHT_FLIPPED_ATTR, False):
            return  # already flipped; reload paths re-enter this hook
        weight = layer.weight.data
        if weight.dim() != 2:
            # Not a plain dense weight; leave the stock behaviour alone.
            return
        weight = weight.transpose(0, 1).contiguous()
        replace_parameter(
            layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        setattr(layer, WEIGHT_FLIPPED_ATTR, True)
        if layer.weight.device.type == "tpu":
            synchronize_tensors([layer.weight])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = cast("TpuLinear", layer)
        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
            # Left in vLLM's [n_out, n_in] for a consumer that reads it raw.
            return super().apply(layer, x, bias)
        return kn_matmul(x, layer.weight, bias)


def kn_matmul(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """`x @ weight (+ bias)` for a weight stored [n_in, n_out]."""
    # weight is [n_in, n_out], so this contracts x's trailing dim against
    # axis 0 with no transpose.
    if bias is None:
        return torch.matmul(x, weight)
    # Keep addmm rather than `matmul(...) + bias`: addmm fuses the bias
    # before rounding to the activation dtype (single rounding, matching
    # compiled graphs and more accurate), whereas stock F.linear on TPU
    # rounds the product before adding the bias and can differ by up to one
    # rounding step (see test_unquantized_linear.py).
    orig_out_shape = (*x.shape[:-1], weight.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    return torch.addmm(bias, x_2d, weight).reshape(orig_out_shape)


class HiddenMajorLMHeadMethod(UnquantizedEmbeddingMethod):
    """LM head whose weight is stored [hidden, vocab shard]
    (`runner.utils.relayout_lm_head`).

    The projection is the plain `(m, k) @ (k, n)` matmul of
    `VllmUnquantizedLinearMethod`, not the `(m, k) @ (n, k)^T` form of vLLM's
    [vocab shard, hidden] layout. Same dtypes, but the compiler accumulates
    the hidden dimension in a different order, so logits can differ in the
    last bf16 bit.
    """

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return kn_matmul(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("a [hidden, vocab] LM head is not an embedding table")


def lm_head_vocab_shard(head: torch.nn.Module) -> int:
    """This rank's vocab rows of `head`, whether its weight is stored in vLLM's
    [vocab shard, hidden] layout or [hidden, vocab shard]
    (`HiddenMajorLMHeadMethod`)."""
    hidden_major = isinstance(head.quant_method, HiddenMajorLMHeadMethod)
    return int(head.weight.shape[1 if hidden_major else 0])


@register_quantization_config(get_tpu_quant_method(UNQUANTIZED))
class VllmUnquantizedConfig(QuantizationConfig, VllmQuantConfig):
    """
    TPU-specific configuration for unquantized models.

    This config is registered under "tpu-unquantized" and provides
    TPU-compatible methods for RoutedExperts and Linear layers.
    """

    # "unquantized" is not one of vLLM's QuantizationMethods names.
    @classmethod
    # pyrefly: ignore[bad-override]
    def get_name(cls) -> str:
        return UNQUANTIZED

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0  # Always supported on TPU

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # No extra configs required

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "VllmUnquantizedConfig":
        return cls()

    # compressed-tensors also calls this with its own config as `self`.
    def get_quant_method(
        self: VllmQuantConfig,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        """
        Return the appropriate quantization method for a layer.

        Args:
            layer: The layer to handle.
            prefix: The parameter prefix (e.g., "model.layers.0.mlp").

        Returns:
            A QuantizeMethodBase implementation, or None to use defaults.
        """
        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            # Skip kv_b_proj: MLAAttention slices W_UK_T/W_UV from unquantized
            # kv_b_proj.weight and quantizes them separately after loading.
            if should_quantize_on_load(prefix) and "kv_b_proj" not in prefix.split("."):
                fp8_config = VllmFp8Config(
                    is_checkpoint_fp8_serialized=False,
                    activation_scheme="dynamic",
                )
                linear_cfg = (
                    self.get_linear_config(layer)
                    if isinstance(layer, LinearBase)
                    else None
                )
                return VllmFp8LinearMethodTPU(fp8_config, linear_cfg, prefix=prefix)

            if isinstance(layer, LinearBase):
                # TPU-native dense linear: canonical (k, n) weight layout so the
                # forward pass is (m, k) @ (k, n) rather than vLLM's
                # (m, k) @ (n, k).T.
                return VllmUnquantizedLinearMethod()
            return None

        if isinstance(layer, RoutedExperts):
            # For MoE layers, use our custom TPU implementation
            moe_config = self.get_moe_config(layer)
            if should_quantize_on_load(prefix):
                if moe_config.has_bias:
                    raise NotImplementedError(
                        f"QUANTIZE_ON_LOAD_PREFIXES matched {prefix}, but FP8 MoE "
                        "on-load quantization does not support expert bias"
                    )
                # BF16 experts are quantized to the MOE_REQUANTIZE_* format
                # (per-channel FP8 by default) after loading.
                fp8_config = VllmFp8Config(
                    is_checkpoint_fp8_serialized=False,
                    activation_scheme="dynamic",
                )
                return VllmFp8MoEMethodTPU(fp8_config, moe_config)
            return VllmUnquantizedFusedMoEMethod(moe_config)

        if isinstance(layer, Attention):
            return None
        return None


def is_unquantized_tpu_quant_config(
    quant_config: QuantizationConfig | None,
) -> bool:
    """Return True when ``quant_config`` represents unquantized TPU weights."""
    return quant_config is None or isinstance(quant_config, VllmUnquantizedConfig)


def _wants_ragged_a2a(method) -> bool:
    """Whether TPU_MOE_RAGGED_A2A and the path a2a_unquantized put the
    method's layer, under EP, on the ragged all-to-all exchange."""
    return (
        ragged_a2a_enabled()
        and method.moe.moe_parallel_config.use_ep
        and decode_switches.get().path("a2a_unquantized")
    )


def _ragged_a2a_opt_out(method) -> str | None:
    """Why the method keeps its layer off the ragged all-to-all exchange
    (expert biases, or a model that runs the experts itself), or None."""
    if not method.allow_ragged_a2a:
        return "whose model runs the experts itself"
    if method.moe.has_bias:
        return "with expert biases"
    return None


def _offers_ragged_a2a(method) -> bool:
    """Whether the method offers its layer to the ragged all-to-all exchange:
    `_wants_ragged_a2a` and no `_ragged_a2a_opt_out`."""
    return _wants_ragged_a2a(method) and _ragged_a2a_opt_out(method) is None


class VllmUnquantizedFusedMoEMethod(TpuMoEActivationMixin, UnquantizedFusedMoEMethod):
    """
    TPU-native implementation of unquantized RoutedExperts.

    Uses is_monolithic=True so vLLM's DefaultMoERunner calls
    apply_monolithic(layer, x, router_logits) directly, bypassing the
    CUDA-only router.select_experts() path.
    """

    # False for layers whose model runs the experts itself: the ragged
    # all-to-all exchange would never run.
    allow_ragged_a2a: bool = True

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        # Parent sets _is_monolithic=False on TPU and skips wiring
        # apply_monolithic.  Override both after super().__init__().
        self.apply_monolithic = self._select_monolithic()
        # TPUModelRunner publishes its padded-token skipping policy while it
        # builds the target and draft models. A layer built outside that scope
        # (only unit tests do) runs the stock path.
        policy = moe_skip_policy.get_active_bf16_policy()
        self._skip_padded_tokens = policy is not None and policy.enabled
        # A layer offered to the ragged exchange leaves its padded tokens
        # unrouted itself (see _forward_monolithic_tpu).
        if (
            policy is not None
            and policy.fallback_reason is not None
            and not _offers_ragged_a2a(self)
        ):
            logger.warning_once(
                "TPU_MOE_SKIP_PADDED_TOKENS is not applied to the bf16 MoE "
                "(%s); falling back to the stock path.",
                policy.fallback_reason,
            )

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        # We need to take control of collective communication (AllGather/ReduceScatter)
        # to pipeline them with MoE computation when chunking is enabled.
        return enable_pipelined_collective_and_compute() or ragged_a2a_supported(self)

    def _select_monolithic(self):
        return self._forward_monolithic_tpu

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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
        ragged_a2a = _offers_ragged_a2a(self)
        if ragged_a2a:
            admit_ragged_a2a(layer, self)
        elif _wants_ragged_a2a(self):
            logger.info_once(
                "TPU_MOE_RAGGED_A2A: unquantized MoE layers %s keep vLLM's "
                "all-gather and reduce-scatter",
                _ragged_a2a_opt_out(self),
            )

        w13_weight = layer.w13_weight.data
        w2_weight = layer.w2_weight.data

        w13_interleave = activation_str == "swigluoai"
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
            # Skipping filters by the boolean padding mask, passed as row_info.
            has_row_info=self._skip_padded_tokens,
        )
        if ragged_a2a:
            prebuild_ragged_a2a_moe(
                layer, self, activation=activation_str, scaled=False
            )

    def _forward_monolithic_tpu(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass using TPU-native GMM kernel."""
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        # Step 1: Routing
        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )
        if ragged_a2a_supported(self):
            if envs.TPU_MOE_SKIP_PADDED_TOKENS:
                topk_ids, topk_weights = token_padding.drop_padded_routes(
                    topk_ids, topk_weights
                )
            return ragged_a2a_fused_moe_gmm(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                w1_scale=None,
                w2_scale=None,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                experts_start=layer._experts_start,
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                # Set by the MoE runner when the owner combine takes the shared
                # expert's partial into the routed op.
                shared_output=getattr(layer, OWNER_SHARED_OUTPUT_ATTR),
                owner_combine=getattr(layer, decode_switches.OWNER_COMBINE_ATTR),
                placed=getattr(layer, PLACED_ATTR),
            )

        use_pipelined = enable_pipelined_collective_and_compute()
        row_info = None
        if self._skip_padded_tokens:
            par = layer.moe_config.moe_parallel_config
            assert not (use_pipelined and par.is_sequence_parallel), (
                "BF16 MoE padded-token skipping does not support "
                "TPU_MOE_SEQUENCE_PARALLEL=1 with TPU_MOE_COLLECTION_CHUNK_SIZE"
            )
            # 1-D boolean padding mask (True = padded) aligned with `x`:
            # pipelined mode receives local rows and gathers the mask inside
            # pipelined_fused_moe_gmm; non-pipelined mode gathers the mask
            # across DP when DP > 1 to match the DP-gathered token buffer.
            row_info = token_padding.get_padding_mask_for_tokens(
                x.shape[0],
                is_local_tensor=use_pipelined,
                is_sequence_parallel=par.is_sequence_parallel,
            )
            assert row_info is not None, "TokenPaddingState is not initialized"
            assert row_info.shape == (x.shape[0],), (
                f"row_info shape ({tuple(row_info.shape)}) != expected ({x.shape[0]},)"
            )
        kwargs: dict[str, Any] = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": None,
            "w2_scale": None,
            "w1_bias": getattr(layer, "w13_bias", None),
            "w2_bias": getattr(layer, "w2_bias", None),
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "skip_padded_tokens": self._skip_padded_tokens,
            "row_info": row_info,
        }
        if use_pipelined:
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        return fused_moe_gmm(**kwargs)

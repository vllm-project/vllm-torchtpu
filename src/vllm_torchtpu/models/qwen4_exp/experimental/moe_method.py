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
"""Model-owned FP8 MoE method for the Qwen3.8-Flash MoE layers.

The shared TPU FP8 MoE method serves every model. `own_moe_layer` turns the
method of one of this model's routed-expert layers, at construction and before
any weight is loaded, into `Qwen4ExpFp8MoEMethod`: the shared weight loading
and processing stay, and on top of them

- the adaptive fused EP MoE op is built from the model's kernel copy
  (kernels/adaptive_fused_moe), which gathers the FP8 activations over a
  leading axis (MOE_ADAPTIVE_AG_LEAD_AXIS), plus a token-sharded variant for
  the sequence-parallel prefill backbone (`SEQUENCE_PARALLEL_OP_ATTR`);
- a layer armed for the fused MoE decode kernel (moe_decode) runs it ahead of
  the adaptive op;
- non-EP layers with any `TPU_MOE_NONEP_*` / `TPU_SC_COMBINE_*` optimization
  enabled run the model-owned non-EP MoE and SparseCore combine copy
  (kernels/nonep_moe).

Layers of any other quantization keep their method.
"""

import dataclasses
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

from . import envs
from .kernels.adaptive_fused_moe import vllm_adapter as adaptive_moe
from .kernels.nonep_moe import vllm_adapter as nonep_moe
from .ops.router_topk_fast import route_with_fast_topk

SEQUENCE_PARALLEL_OP_ATTR = adaptive_moe.FUSED_MOE_EP_SP_OP_ATTR

_NONEP_MOE_CONFIG_FIELDS = frozenset(
    f.name for f in dataclasses.fields(nonep_moe.NonepMoEConfig)
)


def _nonep_moe_config() -> nonep_moe.NonepMoEConfig:
    if envs.TPU_MOE_NONEP_RFORM_PORT:
        permute = "packed_onehot"
        gather = "sc_fp8"
        dispatch_chunks = 2
        combine_presorted = True
    else:
        permute = envs.TPU_MOE_NONEP_PERMUTE
        gather = envs.TPU_MOE_NONEP_GATHER
        dispatch_chunks = int(envs.TPU_MOE_NONEP_DISPATCH_CHUNKS)
        combine_presorted = (
            envs.TPU_MOE_COMBINE_PRESORTED or envs.TPU_MOE_NONEP_COMBINE_PRESORTED
        )
    kwargs: dict[str, Any] = dict(
        permute=permute,
        gather=gather,
        gmm_bucket=int(envs.TPU_MOE_NONEP_GMM_BUCKET),
        gmm_experts_per_visit=int(envs.TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT),
        fused_mlp=envs.TPU_MOE_NONEP_FUSED_MLP,
        combine_packed=envs.TPU_MOE_NONEP_COMBINE_PACKED,
        sc_combine_dense=envs.TPU_SC_COMBINE_DENSE,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE,
        onehot_permute_threshold=envs.ONEHOT_MOE_PERMUTE_THRESHOLD,
        dense_expert_threshold=envs.TPU_MOE_DENSE_EXPERT_THRESHOLD,
    )
    config_fields = _NONEP_MOE_CONFIG_FIELDS
    if "dispatch_chunks" in config_fields:
        kwargs["dispatch_chunks"] = dispatch_chunks
    if "combine_presorted" in config_fields:
        kwargs["combine_presorted"] = combine_presorted
    if "fp4_w4a8" in config_fields:
        kwargs["fp4_w4a8"] = envs.TPU_MOE_NONEP_FP4_W4A8
    if "sorted_counts" in config_fields:
        kwargs["sorted_counts"] = envs.TPU_MOE_NONEP_SORTED_COUNTS
    if "compact_prefill" in config_fields:
        kwargs["compact_prefill"] = envs.TPU_MOE_NONEP_COMPACT_PREFILL
    if "fast_fp8_pack" in config_fields:
        kwargs["fast_fp8_pack"] = envs.TPU_MOE_NONEP_FAST_FP8_PACK
    return nonep_moe.NonepMoEConfig(**kwargs)


def _nonep_moe_eligible(method: VllmFp8MoEMethodTPU, layer: torch.nn.Module) -> bool:
    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None or moe_config.moe_parallel_config.use_ep:
        return False
    if getattr(layer, "_experts_start", None) is not None:
        return False
    from vllm_torchtpu.layers.adapter.fused_moe_decode import (
        fused_moe_decode_supported,
    )
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported

    if (
        fused_moe_ep_supported(method)
        or moe_tp_decode_supported(method)
        or fused_moe_decode_supported(method)
    ):
        return False
    return not enable_pipelined_collective_and_compute()


class Qwen4ExpFp8MoEMethod(VllmFp8MoEMethodTPU):
    """VllmFp8MoEMethodTPU with this model's adaptive, non-EP, and decode ops."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if not self._use_adaptive_fused_moe:
            cfg = _nonep_moe_config()
            moe_config = getattr(layer, "moe_config", None)
            if (
                cfg.enabled
                and moe_config is not None
                and not moe_config.moe_parallel_config.use_ep
                and self._tpu_activation_str is not None
            ):
                nonep_moe.prebuild_fused_moe_kernel(
                    topk=moe_config.experts_per_token,
                    activation=self._tpu_activation_str,
                    use_ep=False,
                    skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
                    topk_weights_float32=self._tpu_topk_weights_float32,
                    config=cfg,
                )
            return
        kwargs = dict(
            # pyrefly: ignore[missing-attribute]
            topk=layer.moe_config.experts_per_token,
            renormalize=layer.renormalize,
            activation=self._tpu_activation_str,
        )
        setattr(
            self,
            adaptive_moe.FUSED_MOE_EP_OP_ATTR,
            # pyrefly: ignore[bad-argument-type]
            adaptive_moe.prebuild_adaptive_fused_moe(layer, **kwargs),
        )
        # pyrefly: ignore[bad-argument-type]
        adaptive_moe.prebuild_sequence_parallel_variant(self, layer, **kwargs)
        if _is_fp4(layer):
            # FP4 scales are per contraction block, never per channel.
            return
        # MOE_ADAPTIVE_2D_CHANNEL_SCALES: [E, N] copies of the per-channel scales.
        adaptive_moe.cache_channel_scales_2d(
            layer,
            # pyrefly: ignore[bad-argument-type]
            layer.w13_weight_scale_inv,
            # pyrefly: ignore[bad-argument-type]
            layer.w2_weight_scale_inv,
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Deferred: the fused decode adapter loads its kernel copy.
        from .moe_decode import fused_moe_decode_forward

        out = fused_moe_decode_forward(self, layer, x, router_logits)
        if out is not None:
            return out
        if self._use_adaptive_fused_moe:
            w1_scale, w2_scale = adaptive_moe.runtime_channel_scales(
                layer,
                # pyrefly: ignore[bad-argument-type]
                layer.w13_weight_scale_inv,
                # pyrefly: ignore[bad-argument-type]
                layer.w2_weight_scale_inv,
            )
            return adaptive_moe.run_adaptive_fused_moe(
                self,
                x,
                # pyrefly: ignore[bad-argument-type]
                layer.w13_weight,
                # pyrefly: ignore[bad-argument-type]
                layer.w2_weight,
                w1_scale,
                w2_scale,
                router_logits,
            )
        cfg = _nonep_moe_config()
        if cfg.enabled and _nonep_moe_eligible(self, layer):
            assert x_scale is None, "TPU FP8 MoE takes unquantized input"
            activation_str = self._tpu_activation_str
            assert activation_str is not None, (
                "[moe] process_weights_after_loading did not run for this layer"
            )
            if envs.VLLM_TPU_ROUTER_TOPK_FAST:
                topk_weights, topk_ids = route_with_fast_topk(
                    layer,
                    x,
                    router_logits,
                    topk_weights_float32=self._tpu_topk_weights_float32,
                    fallback_route_fn=moe_routing.route,
                )
            else:
                topk_weights, topk_ids = moe_routing.route(
                    layer,
                    x,
                    router_logits,
                    topk_weights_float32=bool(self._tpu_topk_weights_float32),
                )
            skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
            if skip_padded_tokens:
                topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
                    topk_ids,
                    topk_weights,
                    is_local_tensor=False,
                )
            return nonep_moe.fused_moe_gmm(
                hidden_states=x,
                # pyrefly: ignore[bad-argument-type]
                w1=layer.w13_weight,
                # pyrefly: ignore[bad-argument-type]
                w2=layer.w2_weight,
                # pyrefly: ignore[bad-argument-type]
                w1_scale=layer.w13_weight_scale_inv,
                # pyrefly: ignore[bad-argument-type]
                w2_scale=layer.w2_weight_scale_inv,
                w1_bias=getattr(layer, "w13_bias", None),
                w2_bias=getattr(layer, "w2_bias", None),
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                experts_start=None,
                # pyrefly: ignore[missing-attribute]
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                skip_padded_tokens=skip_padded_tokens,
                topk_weights_float32=self._tpu_topk_weights_float32,
                config=cfg,
            )
        if x_scale is not None:
            return super().apply_monolithic(layer, x, router_logits, input_ids, x_scale)
        return super().apply_monolithic(layer, x, router_logits, input_ids)


def _is_fp4(layer: torch.nn.Module) -> bool:
    w = getattr(layer, "w13_weight", None)
    return w is not None and w.dtype == torch.float4_e2m1fn_x2


def own_moe_layer(
    routed_experts: torch.nn.Module,
    *,
    sequence_parallel_variant: bool,
) -> bool:
    """Give one routed-expert layer the model-owned FP8 method.

    Call at construction, before weights load. Returns False, leaving the layer
    as it is, unless its method is exactly the shared FP8 MoE method.
    """
    method = getattr(routed_experts, "quant_method", None)
    if type(method) is not VllmFp8MoEMethodTPU:
        return False
    method.__class__ = Qwen4ExpFp8MoEMethod
    if envs.QWEN4_EXP_MOE_FP4:
        # Native FP4 experts: W4A16 GMM (prefill), FP4 adaptive fused EP, and
        # the megakernel's fp4 expert form (MoEModule weight_dtypes e13/e2 =
        # fp4); the FP8 fused decode kernel declines FP4 layers.
        method.moe_requant_override = (
            "float4_e2m1fn",
            int(envs.QWEN4_EXP_MOE_FP4_BLOCK),
        )
    # The served reference's MOE_ADAPTIVE_AG_LEAD_AXIS (default off).
    setattr(
        routed_experts, adaptive_moe.AG_LEAD_AXIS_ATTR, envs.MOE_ADAPTIVE_AG_LEAD_AXIS
    )
    setattr(
        routed_experts,
        adaptive_moe.SEQUENCE_PARALLEL_VARIANT_ATTR,
        bool(sequence_parallel_variant),
    )
    return True

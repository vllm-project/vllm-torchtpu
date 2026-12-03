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
"""Ergo MLPs on TPU: the dense leading MLP and the mixture of experts.

Reference: transformers v5.25.0 ``models/ergo/modeling_ergo.py`` (``ErgoMLP``,
``ErgoSharedExpert``, ``ErgoExperts``, ``ErgoTopkRouter``, ``ErgoMoE``).

TPU layout:

- The routed experts are not vLLM ``RoutedExperts``: vLLM v0.34.0's
  ``FusedMoEConfig`` rejects non-gated activations outside CUDA, XPU and ROCm.
  ``ErgoRoutedExperts`` holds this rank's experts in the checkpoint's
  ``[experts, in, out]`` layout, which is also ``gmm_v2``'s, and runs them
  through ``fused_moe_func``'s rows mode: one row per token and expert, so the
  per-expert output norm runs before the weighted sum.
  TODO: Build on ``RoutedExperts`` once upstream admits non-gated activations
  on out-of-tree platforms.
- Experts are sharded by expert parallelism only (linear placement over the
  ``TP * DP`` ranks), never sliced by TP. With DP attention, tokens are
  gathered over DP, the FP32 sums are reduce-scattered over DP and all-reduced
  over TP.
- The shared expert and the dense MLP are TP-sharded column/row linears.
- Routing uses ``moe_routing.select_experts`` on FP32 router logits from a
  scoped ``Precision.HIGHEST`` matmul (``fp32_matmul``).
"""

import math
from collections.abc import Iterable
from typing import cast

import jax.numpy as jnp
import torch
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.ep_weight_filter import (
    compute_local_expert_ids,
)

from vllm_torchtpu import utils
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.custom_ops.fp32_matmul_op import (
    fp32_matmul,
    prebuild_fp32_matmul_op,
)
from vllm_torchtpu.layers.adapter.fused_moe import (
    fused_moe_gmm,
    load_kmajor_fp4,
    mxfp4_e8m0_to_kernel_scale,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.core.quantization import (
    MXFP4_BLOCK_SIZE,
    dequantize_mxfp4_packed,
)
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity

from .config import ErgoConfig
from .layers import ErgoExpertOutputNorm, ErgoRMSNorm, relu2

_ACTIVATION = "relu2_no_mul"


class ErgoMLP(nn.Module):
    """Non-gated ReLU² MLP used by both dense layers and the MoE shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int, prefix: str):
        super().__init__()
        dense = VllmUnquantizedConfig()
        self.up = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(relu2(self.up(x)[0]))[0]


def reference_expert_rows(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    first_expert: int,
) -> torch.Tensor:
    """Plain-torch ``[tokens, top_k, hidden]`` outputs of the experts in
    ``up_proj``/``down_proj``, which hold global experts ``first_expert`` on.
    Rows of other experts are zero."""
    tokens, top_k = expert_ids.shape
    local_ids = expert_ids.long() - first_expert
    owned = (local_ids >= 0) & (local_ids < up_proj.shape[0])
    flat_ids = local_ids.clamp(0, up_proj.shape[0] - 1).reshape(-1)
    inputs = x[:, None, :].expand(-1, top_k, -1).reshape(-1, 1, x.shape[-1])
    hidden = torch.bmm(inputs, up_proj.index_select(0, flat_ids))
    activated = relu2(hidden.float()).to(x.dtype)
    rows = torch.bmm(activated, down_proj.index_select(0, flat_ids))
    rows = rows.reshape(tokens, top_k, down_proj.shape[-1])
    return rows.masked_fill(~owned[..., None], 0)


class ErgoRoutedExperts(nn.Module):
    """This EP rank's routed experts, in the checkpoint's stacked layout."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: torch.dtype,
        *,
        ep_size: int,
        ep_rank: int,
        quantization: str | None = None,
    ):
        super().__init__()
        if quantization not in (None, "mxfp4"):
            raise NotImplementedError(
                f"Ergo routed experts support BF16 and MXFP4 only, got {quantization!r}"
            )
        self.is_mxfp4 = quantization == "mxfp4"
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.use_ep = ep_size > 1
        local_ids = compute_local_expert_ids(self.num_experts, ep_size, ep_rank)
        owned = range(self.num_experts) if local_ids is None else sorted(local_ids)
        # fused_moe_func maps global to local ids by subtracting the first one.
        if not owned or list(owned) != list(range(owned[0], owned[-1] + 1)):
            raise NotImplementedError(
                "Ergo routed experts require contiguous linear EP expert ids; "
                f"got {list(owned)}"
            )
        self.first_expert = owned[0]
        local_experts = len(owned)
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        if self.is_mxfp4:
            if hidden % MXFP4_BLOCK_SIZE or inter % MXFP4_BLOCK_SIZE:
                raise ValueError(
                    f"MXFP4 Ergo experts require hidden_size ({hidden}) and "
                    f"moe_intermediate_size ({inter}) divisible by "
                    f"{MXFP4_BLOCK_SIZE}"
                )
            # Released MXFP4 layout: [E, out, in/2] U8 packed + [E, out, in/32] E8M0.
            self.up_proj = nn.Parameter(
                torch.empty(local_experts, inter, hidden // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(local_experts, hidden, inter // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            self.up_proj_scale = nn.Parameter(
                torch.empty(
                    local_experts, inter, hidden // MXFP4_BLOCK_SIZE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            self.down_proj_scale = nn.Parameter(
                torch.empty(
                    local_experts, hidden, inter // MXFP4_BLOCK_SIZE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
        else:
            self.up_proj = nn.Parameter(
                torch.empty(local_experts, hidden, inter, dtype=dtype),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(local_experts, inter, hidden, dtype=dtype),
                requires_grad=False,
            )
            self.register_parameter("up_proj_scale", None)
            self.register_parameter("down_proj_scale", None)
        # Real tensor data rather than a Python int, so that every EP rank
        # compiles the same program (see register_experts_start_buffer).
        self.register_buffer(
            "experts_start",
            torch.tensor(self.first_expert, dtype=torch.int32),
            persistent=False,
        )
        parity = get_moe_reference_parity(get_current_vllm_config_or_none())
        self.topk_weights_float32 = parity.topk_weights_float32
        # Build the rows op outside torch.compile tracing.
        prebuild_fused_moe_kernel(
            topk=self.top_k,
            activation=_ACTIVATION,
            use_ep=self.use_ep,
            rhs_quant_dtype=jnp.float4_e2m1fn if self.is_mxfp4 else None,
            topk_weights_float32=self.topk_weights_float32,
            return_rows=True,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Loads stacked expert tensors holding either every expert or, when
        the loader read only this rank's rows, the local ones."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                expected_fmt = "mxfp4" if self.is_mxfp4 else "bf16"
                raise ValueError(
                    f"Unexpected Ergo expert tensor {name!r} for quantization="
                    f"{expected_fmt!r}; expected one of {sorted(params)}"
                )
            param = params[name]
            if tensor.shape[0] == self.num_experts:
                tensor = tensor[self.first_expert : self.first_expert + param.shape[0]]
            if tensor.shape != param.shape:
                raise ValueError(
                    f"Ergo expert tensor {name} has shape {tuple(tensor.shape)}; "
                    f"expected {tuple(param.shape)} for this rank's experts or "
                    f"{(self.num_experts, *param.shape[1:])} for all of them"
                )
            # One upload that replaces the parameter: on TPU an in-place write
            # is a program that rewrites the whole parameter.
            param.data = tensor.to(device=param.device, dtype=param.dtype)
            if param.device.type == "tpu":
                utils.synchronize_tensors([param.data])
            loaded.add(name)
        return loaded

    def _initialize_dummy_mxfp4_weights(self) -> None:
        """Replace uninitialized uint8 buffers under ``--load-format dummy``.

        ``torch.empty(..., dtype=torch.uint8)`` can contain ``0xff`` in the
        E8M0 scale tensors, which decodes to NaN/Inf in ``gmm_v2``. Kept local
        because ``ErgoRoutedExperts`` uses ``up_proj``/``down_proj`` names and
        a deterministic fill instead of ``TpuRoutedExperts`` RNG sign bits.
        """
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        if vllm_config.load_config.load_format != "dummy":
            return
        up_scale_param = cast(nn.Parameter, self.up_proj_scale)
        down_scale_param = cast(nn.Parameter, self.down_proj_scale)
        for packed_param, scale_param in (
            (self.up_proj, up_scale_param),
            (self.down_proj, down_scale_param),
        ):
            # 0x11 encodes two +0.5 E2M1 nibbles; fan-in E8M0 scale keeps
            # matmul outputs finite and bounded.
            packed_param.data.fill_(0x11)
            fan_in = packed_param.shape[-1] * 2
            scale_code = max(0, min(254, 127 - round(0.5 * math.log2(fan_in))))
            scale_param.data.fill_(scale_code)

    def process_weights_after_loading(self) -> None:
        """Convert loaded MXFP4 checkpoint weights/scales into gmm_v2 layout."""
        if not self.is_mxfp4 or self.up_proj.dtype != torch.uint8:
            return
        self._initialize_dummy_mxfp4_weights()
        if self.up_proj.device.type != "tpu":
            return
        up_scale_param = cast(nn.Parameter, self.up_proj_scale)
        down_scale_param = cast(nn.Parameter, self.down_proj_scale)
        up_weight = load_kmajor_fp4(utils.fresh_buffer(self.up_proj.data))
        down_weight = load_kmajor_fp4(utils.fresh_buffer(self.down_proj.data))
        up_scale = mxfp4_e8m0_to_kernel_scale(up_scale_param.data)
        down_scale = mxfp4_e8m0_to_kernel_scale(down_scale_param.data)
        self.up_proj = nn.Parameter(up_weight, requires_grad=False)
        self.down_proj = nn.Parameter(down_weight, requires_grad=False)
        self.up_proj_scale = nn.Parameter(up_scale, requires_grad=False)
        self.down_proj_scale = nn.Parameter(down_scale, requires_grad=False)
        utils.synchronize_tensors(
            [
                self.up_proj.data,
                self.down_proj.data,
                self.up_proj_scale.data,
                self.down_proj_scale.data,
            ]
        )

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor, expert_ids: torch.Tensor
    ) -> torch.Tensor:
        """Unweighted ``[tokens, top_k, hidden]`` rows of this rank's experts."""
        if x.device.type != "tpu":
            if self.is_mxfp4:
                up = dequantize_mxfp4_packed(
                    self.up_proj,
                    cast(nn.Parameter, self.up_proj_scale),
                    axis=-1,
                    out_dtype=x.dtype,
                ).transpose(1, 2)
                down = dequantize_mxfp4_packed(
                    self.down_proj,
                    cast(nn.Parameter, self.down_proj_scale),
                    axis=-1,
                    out_dtype=x.dtype,
                ).transpose(1, 2)
            else:
                up, down = self.up_proj, self.down_proj
            return reference_expert_rows(x, expert_ids, up, down, self.first_expert)
        return fused_moe_gmm(
            x,
            self.up_proj,
            self.down_proj,
            self.up_proj_scale,
            self.down_proj_scale,
            None,
            None,
            weights,
            expert_ids,
            cast(torch.Tensor, self.experts_start) if self.use_ep else None,
            topk=self.top_k,
            activation=_ACTIVATION,
            rhs_quant_dtype=jnp.float4_e2m1fn if self.is_mxfp4 else None,
            topk_weights_float32=self.topk_weights_float32,
            return_rows=True,
        )


class ErgoMoE(nn.Module):
    """Routed experts plus the shared expert every token goes through."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: torch.dtype,
        prefix: str,
        *,
        use_ep: bool,
        quantization: str | None = None,
    ):
        super().__init__()
        self.tp_size = tp_size = get_tensor_model_parallel_world_size()
        self.use_ep = use_ep
        dp_group = get_dp_group() if use_ep else None
        dp_size = dp_group.world_size if dp_group is not None else 1
        self.dp_group = dp_group if dp_size > 1 else None
        self.top_k = config.num_experts_per_tok
        dense = VllmUnquantizedConfig()
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            params_dtype=torch.float32,
            quant_config=dense,
            prefix=f"{prefix}.gate",
        )
        # route() reads the router weight directly, without a quantized matmul.
        if not isinstance(self.gate.quant_method, VllmUnquantizedLinearMethod):
            raise ValueError(
                f"Ergo TPU reads the {prefix}.gate router weight in FP32; "
                "QUANTIZE_ON_LOAD_PREFIXES must not select it"
            )
        self.gate.register_parameter(
            "e_score_correction_bias",
            nn.Parameter(
                torch.empty(config.num_experts, dtype=torch.float32),
                requires_grad=False,
            ),
        )
        # Read by moe_routing.select_experts.
        # pyrefly: ignore[bad-argument-type]
        self.gate.routed_scaling_factor = config.moe_routed_scaling_factor
        # torch's Module.__setattr__ stub only accepts modules and tensors.
        # pyrefly: ignore[bad-argument-type]
        self.gate.use_grouped_topk = False
        # The EP rank of a DP x TP rank, as vLLM's loader and expert map derive it.
        ep_rank = utils.ep_rank(
            dp_rank=dp_group.rank_in_group if dp_group is not None else 0,
            tp_rank=get_tensor_model_parallel_rank(),
            tp_size=tp_size,
        )
        self.experts = ErgoRoutedExperts(
            config,
            dtype,
            ep_size=tp_size * dp_size if use_ep else 1,
            ep_rank=ep_rank if use_ep else 0,
            quantization=quantization,
        )
        self.expert_output_norm = ErgoExpertOutputNorm(
            self.experts.up_proj.shape[0],
            config.hidden_size,
            config.rms_norm_eps,
            num_experts=config.num_experts,
            first_expert=self.experts.first_expert,
        )
        self.shared_expert = ErgoMLP(
            config.hidden_size,
            config.shared_intermediate_size,
            f"{prefix}.shared_expert",
        )
        self.shared_expert_output_norm = ErgoRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        # Build the router op outside torch.compile tracing.
        prebuild_fp32_matmul_op()

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 routing weights and int32 global expert ids for each token."""
        # Expert selection is sensitive to logit rounding; TPU FP32 matmuls
        # otherwise run as BF16 passes.
        logits = fp32_matmul(x, cast(torch.Tensor, self.gate.weight))
        weights, ids = moe_routing.select_experts(
            x.float(),
            logits,
            topk=self.top_k,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=self.gate,
        )
        # The reference rounds the weights to the branch dtype.
        return weights.to(x.dtype).float(), ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared_expert_output_norm(self.shared_expert(x))
        weights, ids = self.route(x)
        routed_x = x
        if self.dp_group is not None:
            # Gather once per TP lane so replicated tokens are counted only once.
            routed_x = self.dp_group.all_gather(x, dim=0)
            weights = self.dp_group.all_gather(weights, dim=0)
            ids = self.dp_group.all_gather(ids, dim=0)
        rows = self.experts(routed_x, weights, ids)
        # Each expert's output is normalized and rounded before the weighted sum.
        routes = self.expert_output_norm(rows, ids)
        routed = (routes.float() * weights.unsqueeze(-1)).sum(dim=1)
        if self.dp_group is not None:
            # Return this DP engine's rows before the remaining TP reduction.
            routed = self.dp_group.reduce_scatter(routed.contiguous(), dim=0)
        if self.use_ep and self.tp_size > 1:
            # Each TP rank holds different experts; add their sums.
            routed = tensor_model_parallel_all_reduce(routed.contiguous())
        return routed.to(x.dtype) + shared

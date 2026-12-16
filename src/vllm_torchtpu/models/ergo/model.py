# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Ergo MoE text model (`ErgoForCausalLM`) on TPU.

Follows the layer structure, parameter names and rounding points of upstream
vLLM's `vllm/models/ergo/nvidia/model.py`, `attention.py`, `moe.py` and
`norm.py`. The residual stream stays in FP32 and is rounded to BF16 only at
projection inputs. TPU changes:

- The fused CUDA ops are the PyTorch functions in `ops.py`.
- Router logits come from a full-precision FP32 matmul of the BF16 router
  weight, kept in the checkpoint's [in, out] layout.
- The MXFP8 routed experts (`ErgoExperts`) run as one Pallas custom op
  (`kernels/routed_experts.py`) that also applies the per-expert output
  RMSNorm and the top-k sum. Under expert parallelism each rank sums its own
  experts' routes and one all-reduce adds the ranks' sums together with the
  shared expert's partial output.
- Not ported: sequence parallelism, MegaMoE, the specialized decode, EAGLE-3
  aux hidden states, EPLB and TP-sharded (non-EP) experts;
  `config.TPUErgoConfig` rejects them.
"""

from collections.abc import Iterable, Sequence
from typing import cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.custom_ops.fp32_matmul_op import (
    fp32_matmul,
    prebuild_fp32_matmul_op,
)
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.utils import fresh_buffer

from . import ops
from .hf_config import ErgoConfig
from .kernels.vllm_adapter import prebuild_routed_experts_op, routed_experts_op


def _ergo_config(vllm_config: VllmConfig) -> ErgoConfig:
    return cast(ErgoConfig, vllm_config.model_config.hf_config)


class ErgoNorm(nn.Module):
    """An RMSNorm weight in FP32; `ops` applies it."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return ops.rms_norm(x, self.weight, self.eps, out_dtype)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's `<name>.scale`."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(size, dtype=torch.float32))


class ErgoResidual(nn.Module):
    """Coefficients of `sigmoid(s) * branch + sqrt(1 - sigmoid(s)²) * residual`
    (`ops.residual_coefficients`), computed from the checkpoint's `scale`."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        branch, residual = ops.residual_coefficients(self.scale.data)
        self.branch_coefficient.copy_(branch)
        self.residual_coefficient.copy_(residual)


class ErgoAttention(nn.Module):
    """GQA with per-head QK RMSNorm; local (sliding-window) layers use
    interleaved RoPE, global layers no position encoding."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        config = _ergo_config(vllm_config)
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = ErgoNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoNorm(config.head_dim, config.rms_norm_eps)
        # The FP32 cos/sin cache covers max_model_len positions, not the
        # checkpoint's 1M max_position_embeddings (512 MB).
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=min(
                    config.max_position_embeddings,
                    vllm_config.model_config.max_model_len,
                ),
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=vllm_config.cache_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = ops.qk_norm_rope(
            q,
            k,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            eps=self.eps,
            positions=positions,
            rotary_emb=self.rotary_emb,
        )
        output, _ = self.wo(self.attn(q, k, v))
        return output


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading `num_dense_blocks` layers."""

    def __init__(
        self, config: ErgoConfig, quant_config: QuantizationConfig | None, prefix: str
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        output, _ = self.down(ops.relu2(up))
        return output


class ErgoSharedExpert(nn.Module):
    """The TP-sharded ReLU² shared expert; returns this rank's partial output."""

    def __init__(
        self, config: ErgoConfig, quant_config: QuantizationConfig | None, prefix: str
    ) -> None:
        super().__init__()
        assert config.shared_intermediate_size is not None
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up_proj(x)
        output, _ = self.down_proj(ops.relu2(up))
        return output


class ErgoRouter(nn.Module):
    """FP32 router logits from the BF16 `[hidden, experts]` checkpoint weight.

    Also holds what `moe_routing.select_experts` reads: the score correction
    bias (the checkpoint's `router_bias`) and the routed scaling factor.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.hidden_size, config.num_experts, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        self.use_grouped_topk = False
        prebuild_fp32_matmul_op()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BF16 products are exact in FP32; the TPU default would round the
        # FP32 accumulation through BF16 passes.
        return fp32_matmul(x, self.weight)


def _local_experts_loader(start: int, count: int):
    """Weight loader of a stacked `[experts, ...]` checkpoint tensor that keeps
    this rank's `count` experts from `start`, in one write."""

    def load(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.shape == (count, *loaded_weight.shape[1:]), (
            param.shape,
            loaded_weight.shape,
        )
        param.data.copy_(loaded_weight[start : start + count])

    return load


class ErgoExperts(nn.Module):
    """This rank's MXFP8 ReLU² routed experts and their output norm weights.

    Parameters keep the checkpoint's names and layout (`[E, out, in]` E4M3,
    `[E, out, in / 32]` E8M0 bytes); `process_weights_after_loading` lays them
    out for gmm_v2 (`[E, in, out]` and `[E, in / 32, 1, out]` FP32 scales).
    """

    def __init__(self, config: ErgoConfig, use_ep: bool) -> None:
        super().__init__()
        assert config.moe_intermediate_size is not None
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.eps = config.rms_norm_eps
        self.use_ep = use_ep
        ep_rank, ep_size = (
            (get_ep_group().rank_in_group, get_ep_group().world_size)
            if use_ep
            else (0, 1)
        )
        # Linear placement, as `TPUErgoConfig` requires.
        num_local = num_experts // ep_size
        start = ep_rank * num_local
        fp8, block = torch.float8_e4m3fn, ops.MXFP8_BLOCK
        shapes = {
            "up_proj": ((num_local, inter, hidden), fp8),
            "up_proj_scale": ((num_local, inter, hidden // block), torch.uint8),
            "down_proj": ((num_local, hidden, inter), fp8),
            "down_proj_scale": ((num_local, hidden, inter // block), torch.uint8),
            "expert_output_norm_scale": ((num_local, hidden), torch.float32),
        }
        for name, (shape, dtype) in shapes.items():
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(
                param, {"weight_loader": _local_experts_loader(start, num_local)}
            )
            self.register_parameter(name, param)
        # A runtime operand, so every EP rank compiles the same program.
        self.register_buffer(
            "experts_start",
            torch.tensor(start, dtype=torch.int32) if use_ep else None,
            persistent=False,
        )
        prebuild_routed_experts_op(topk=self.top_k, eps=self.eps, use_ep=use_ep)

    def process_weights_after_loading(self) -> None:
        # gmm_v2's one-byte scales are E4M3, so the E8M0 bytes widen to FP32:
        # 4x their HBM (~8.5 GB instead of ~2.1 GB per device at TP16/EP16).
        for weight, scale in (
            (self.up_proj, self.up_proj_scale),
            (self.down_proj, self.down_proj_scale),
        ):
            weight.data = fresh_buffer(weight.data.transpose(1, 2))
            scale_fp32 = e8m0_to_fp32_bits(scale.data).transpose(1, 2).unsqueeze(2)
            scale.data = fresh_buffer(scale_fp32)

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's share of the routed output, [tokens, hidden] in BF16."""
        args = (
            x,
            self.up_proj,
            self.up_proj_scale,
            self.down_proj,
            self.down_proj_scale,
            self.expert_output_norm_scale,
            topk_weights,
            topk_ids,
        )
        if x.device.type != "tpu":
            start = None if self.experts_start is None else int(self.experts_start)
            return ops.routed_experts_reference(*args, start, self.eps)
        experts_start = self.experts_start
        if experts_start is None:
            # Not read without EP; the op still takes a tensor in its place.
            experts_start = torch.zeros((), dtype=torch.int32, device=x.device)
        return routed_experts_op(
            *args, experts_start, topk=self.top_k, eps=self.eps, use_ep=self.use_ep
        )


# Tokens from which the MoE layer all-reduces the shared expert's output and the
# routed output separately instead of stacking them (the stack is a full copy).
_SPLIT_ALL_REDUCE_MIN_TOKENS = 1024


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        config = _ergo_config(vllm_config)
        self.top_k = config.num_experts_per_tok
        self.tp_size = get_tensor_model_parallel_world_size()
        self.gate = ErgoRouter(config)
        self.experts = ErgoExperts(
            config, use_ep=vllm_config.parallel_config.enable_expert_parallel
        )
        self.shared_expert = ErgoSharedExpert(
            config, quant_config, prefix=f"{prefix}.shared_expert"
        )
        self.shared_expert_output_norm = ErgoNormScale(config.hidden_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies."""
        topk_weights, topk_ids = moe_routing.select_experts(
            x.float(),
            self.gate(x),
            topk=self.top_k,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=self.gate,
        )
        # Each rank holds its experts' BF16 sum (upstream's per-rank rounding
        # under EP) and a TP shard of the shared expert. Both branches read
        # the shared expert's weights first: the traces on either side of the
        # token threshold must lift parameters in one order.
        shared = self.shared_expert(x)
        if (
            self.tp_size > 1
            and shape_variants.can_branch_on_token_count()
            and x.shape[0] >= _SPLIT_ALL_REDUCE_MIN_TOKENS
        ):
            # Large (prefill) steps: two all-reduces without the stack copy.
            shared = tensor_model_parallel_all_reduce(shared)
            routed = self.experts(x, topk_weights, topk_ids)
            return tensor_model_parallel_all_reduce(routed), shared
        routed = self.experts(x, topk_weights, topk_ids)
        if self.tp_size > 1:
            # Small steps: one latency-bound all-reduce adds both.
            routed, shared = tensor_model_parallel_all_reduce(
                torch.stack([routed, shared])
            ).unbind(0)
        return routed, shared


class ErgoDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        config = _ergo_config(vllm_config)
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        quant_config = vllm_config.quant_config
        self.eps = eps
        self.attention_norm = ErgoNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            vllm_config, layer_id, quant_config, prefix=f"{prefix}.attention"
        )
        self.post_attention_norm = ErgoNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoNorm(hidden_size, eps)
        self.feed_forward: ErgoMLP | ErgoMoE = (
            ErgoMoE(vllm_config, quant_config, prefix=f"{prefix}.feed_forward")
            if config.is_moe_layer(layer_id)
            else ErgoMLP(config, quant_config, prefix=f"{prefix}.feed_forward")
        )
        self.post_ffn_norm = ErgoNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input; returns the new FP32 residual and
        the input of the next projection, normed with `next_norm_weight`."""
        residual, ffn_input = ops.residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.eps,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return ops.residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm_weight,
            self.eps,
            shared=shared,
            shared_scale=shared_scale,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class ErgoModel(nn.Module):
    """The decoder stack; returns the final-normed BF16 hidden states."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _ergo_config(vllm_config)
        # Names the compile cache directory (_patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.dtype = vllm_config.model_config.dtype
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                vllm_config, layer_id, prefix=f"{prefix}.layers.{layer_id}"
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoNorm(config.hidden_size, config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        layers = cast(Sequence[ErgoDecoderLayer], self.layers)
        residual = inputs_embeds.float()
        hidden_states = layers[0].attention_norm(residual, self.dtype)
        next_norm_weights = [layer.attention_norm.weight for layer in layers[1:]]
        next_norm_weights.append(self.norm.weight)
        for layer, next_norm_weight in zip(layers, next_norm_weights):
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm_weight
            )
        # The last layer applied the final norm.
        return hidden_states


class ErgoForCausalLM(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".router_bias": ".gate.e_score_correction_bias",
            ".shared_up_proj": ".shared_expert.up_proj.weight",
            ".shared_down_proj": ".shared_expert.down_proj.weight",
            ".expert_output_norm.scale": ".experts.expert_output_norm_scale",
            ".up_proj": ".experts.up_proj",
            ".up_proj_scale": ".experts.up_proj_scale",
            ".down_proj": ".experts.down_proj",
            ".down_proj_scale": ".experts.down_proj_scale",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _ergo_config(vllm_config)
        self.config = config
        self.model = ErgoModel(
            vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model"
        )
        # BF16 weight; `head_dtype` (FP32 in ErgoConfig) sets the logits dtype.
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.lm_head" if prefix else "lm_head",
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "TPUErgoConfig rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @staticmethod
    def _transpose_shared_expert(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The shared expert is stored `[in, out]`; the router stays `[in, out]`
        # for `ErgoRouter`.
        for name, weight in weights:
            if name.endswith((".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            self._transpose_shared_expert(weights), mapper=self.hf_to_vllm_mapper
        )

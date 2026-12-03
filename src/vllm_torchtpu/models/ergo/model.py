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
"""Ergo text model on TPU, with TP-sharded dense weights, DP attention and EP
experts.

Reference: transformers v5.25.0 ``models/ergo/modeling_ergo.py``
(``ErgoAttention``, ``ErgoDecoderLayer``, ``ErgoModel``, ``ErgoForCausalLM``)
and its checkpoint renames in ``conversion_mapping.py``; upstream vLLM serves
the model with CUDA kernels in vllm-project/vllm#71117.

TPU changes:

- Modules keep the released checkpoint's names (``layers.N.attention.wqkv``,
  ``feed_forward``, ``post_attention_residual.scale``, ...), so only the
  top-level names, the router and the ``[in, out]`` shared-expert weights are
  mapped at load.
- The residual stream is FP32; projections run in the model dtype. Norms, the
  q/k RoPE and the residual gates are unfused FP32 (``layers``).
- Sliding-window layers use vLLM's FP32 rotary embedding (interleaved pairs);
  global layers have no position encoding.
- Supports TP, DP attention and EP; no PP, context parallelism, EPLB or LoRA.
  Experts are sharded by EP only, so more than one rank requires
  ``--enable-expert-parallel``.
"""

from collections.abc import Iterable
from typing import cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)

from .config import ErgoConfig
from .layers import ErgoResidualGate, ErgoRMSNorm
from .moe import ErgoMLP, ErgoMoE

# Checkpoint tensors stored [in_features, out_features].
_IN_OUT_SUFFIXES = (".gate_kernel", ".shared_up_proj", ".shared_down_proj")
# Stacked [experts, ...] tensors of the routed experts, their block scales,
# and their per-expert output norm scales.
_STACKED_EXPERT_SUFFIXES = (
    ".feed_forward.up_proj",
    ".feed_forward.down_proj",
    ".feed_forward.up_proj_scale",
    ".feed_forward.down_proj_scale",
    ".feed_forward.expert_output_norm.scale",
)


class ErgoAttention(nn.Module):
    """GQA with per-head q/k RMSNorm."""

    def __init__(
        self, config: ErgoConfig, vllm_config: VllmConfig, layer_idx: int, prefix: str
    ):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp
        self.num_kv_heads = max(1, config.num_key_value_heads // tp)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        dense = VllmUnquantizedConfig()
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.wo",
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        is_local = config.is_local_layer(layer_idx)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                vllm_config.model_config.max_model_len,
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
            # Folded into the FP32 attention softmax scale; unlike the reference,
            # this does not round the scaled queries to BF16 before QK^T.
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            # vLLM's window counts the current token, as the checkpoint's does.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim))
        if self.rotary_emb is not None:
            # FP32 inputs keep the FP32 cos/sin table; round once afterwards.
            q, k = self.rotary_emb(positions, q.float(), k.float())
            q, k = q.to(x.dtype), cast(torch.Tensor, k).to(x.dtype)
        out = self.attn(q.flatten(1), k.flatten(1), v)
        return self.wo(out)[0]


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self, config: ErgoConfig, vllm_config: VllmConfig, layer_idx: int, prefix: str
    ):
        super().__init__()
        self.dtype = cast(torch.dtype, vllm_config.model_config.dtype)
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config, vllm_config, layer_idx, f"{prefix}.attention"
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidualGate(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward: ErgoMoE | ErgoMLP
        if config.is_moe_layer(layer_idx):
            self.feed_forward = ErgoMoE(
                config,
                self.dtype,
                f"{prefix}.feed_forward",
                use_ep=vllm_config.parallel_config.enable_expert_parallel,
                quantization=vllm_config.model_config.quantization,
            )
        else:
            self.feed_forward = ErgoMLP(
                config.hidden_size,
                config.first_dense_intermediate_size,
                f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden_size)

    def forward(self, positions: torch.Tensor, stream: torch.Tensor) -> torch.Tensor:
        """Maps the FP32 residual stream to the next layer's."""
        branch = self.attention(
            positions, self.attention_norm(stream, out_dtype=self.dtype)
        )
        stream = self.post_attention_residual(
            self.post_attention_norm(branch, out_dtype=stream.dtype), stream
        )
        branch = self.feed_forward(self.ffn_norm(stream, out_dtype=self.dtype))
        return self.post_ffn_residual(
            self.post_ffn_norm(branch, out_dtype=stream.dtype), stream
        )


@support_torch_compile
class ErgoModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        # The compile wrapper keys the on-disk compile cache on self.prefix.
        self.prefix = prefix
        config = cast(ErgoConfig, vllm_config.model_config.hf_config)
        self.residual_dtype = torch.float32
        self.dtype = cast(torch.dtype, vllm_config.model_config.dtype)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=self.residual_dtype,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                ErgoDecoderLayer(config, vllm_config, i, f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_input_ids(input_ids)
        else:
            x = inputs_embeds
        x = x.to(self.residual_dtype)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x, out_dtype=self.dtype)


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
            ".shared_up_proj": ".shared_expert.up.weight",
            ".shared_down_proj": ".shared_expert.down.weight",
            ".shared_expert_output_norm.scale": ".shared_expert_output_norm.weight",
            ".feed_forward.up_proj": ".feed_forward.experts.up_proj",
            ".feed_forward.down_proj": ".feed_forward.experts.down_proj",
            ".feed_forward.up_proj_scale": ".feed_forward.experts.up_proj_scale",
            ".feed_forward.down_proj_scale": ".feed_forward.experts.down_proj_scale",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = config = cast(ErgoConfig, vllm_config.model_config.hf_config)
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.enable_eplb
        ):
            raise NotImplementedError(
                "Ergo TPU supports TP, DP attention and EP; "
                "PP, context parallelism and EPLB are not supported"
            )
        use_ep = parallel.enable_expert_parallel
        tp_size = get_tensor_model_parallel_world_size()
        if (tp_size > 1 or parallel.data_parallel_size > 1) and not use_ep:
            raise NotImplementedError(
                "Ergo TPU shards its routed experts by expert parallelism only; "
                "pass --enable-expert-parallel with TP or DP"
            )
        if use_ep and parallel.expert_placement_strategy != "linear":
            raise NotImplementedError("Ergo EP requires linear expert placement")
        if use_ep and config.num_experts % (tp_size * parallel.data_parallel_size):
            raise ValueError("Ergo expert count must be divisible by TP * DP")
        if config.tie_word_embeddings:
            raise NotImplementedError("Ergo TPU expects an untied output projection")
        if config.moe_routing_method != "sigmoid_topk":
            raise NotImplementedError(
                "Ergo TPU routes with sigmoid_topk, got "
                f"moe_routing_method={config.moe_routing_method!r}"
            )
        if not config.moe_expert_output_rms_norm or config.moe_latent_size:
            raise NotImplementedError(
                "Ergo TPU expects per-expert output norms and no latent MoE "
                "projection (moe_expert_output_rms_norm=true, moe_latent_size=0)"
            )
        quant = vllm_config.model_config.quantization
        if quant not in (None, "mxfp4"):
            raise NotImplementedError(
                "Ergo TPU serves the BF16 and MXFP4 checkpoints only, got "
                f"quantization={quant}"
            )
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}lm_head"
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
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return None if logits is None else logits.float()

    @staticmethod
    def is_stacked_expert_weight(name: str) -> bool:
        """Whether checkpoint tensor ``name`` stacks one row per routed expert,
        so that an EP rank needs only its own rows of it."""
        return name.endswith(_STACKED_EXPERT_SUFFIXES)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def vllm_layout(weights: Iterable[tuple[str, torch.Tensor]]):
            for name, tensor in weights:
                if name.endswith(_IN_OUT_SUFFIXES):
                    tensor = tensor.t()
                yield name, tensor

        loader = AutoWeightsLoader(self)
        return loader.load_weights(vllm_layout(weights), mapper=self.hf_to_vllm_mapper)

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
"""MiniMax-M3.1-Flash text backbone for vLLM-TorchTPU."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    extract_layer_index,
    maybe_prefix,
)

from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MLP, MiniMaxM3MoE

_VISION_PREFIXES = (
    "vision_tower.",
    "multi_modal_projector.",
    "patch_merge_mlp.",
)


def _is_moe_layer(config: Any, layer_id: int) -> bool:
    moe_freq = getattr(config, "moe_layer_freq", None)
    if moe_freq is not None:
        return bool(moe_freq[layer_id])
    mlp_types = getattr(config, "mlp_layer_types", None)
    if mlp_types is not None:
        return mlp_types[layer_id] == "sparse"
    return layer_id >= 3


class MiniMaxM3DecoderLayer(nn.Module):
    """One MiniMax-M3.1 decoder layer: MSA attention + Dense MLP or 128-expert MoE."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        layer_idx = extract_layer_index(prefix)
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        self.input_layernorm = GemmaRMSNorm(int(config.hidden_size), eps=eps)
        self.self_attn = MiniMaxM3SparseAttention(
            config,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm = GemmaRMSNorm(int(config.hidden_size), eps=eps)

        self.is_moe = _is_moe_layer(config, layer_idx)
        if self.is_moe:
            self.block_sparse_moe = MiniMaxM3MoE(
                config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.block_sparse_moe",
            )
            self.mlp: nn.Module | None = None
        else:
            dense_inter = int(
                getattr(
                    config,
                    "dense_intermediate_size",
                    getattr(config, "intermediate_size", 12288),
                )
            )
            self.mlp = MiniMaxM3MLP(
                config,
                intermediate_size=dense_inter,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
            self.block_sparse_moe = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

        hidden_states = self.self_attn(positions, hidden_states)

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        if self.is_moe:
            assert self.block_sparse_moe is not None
            hidden_states = self.block_sparse_moe(hidden_states)
        else:
            assert self.mlp is not None
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class MiniMaxM3Model(nn.Module, EagleModelMixin):
    """60-layer MiniMax-M3.1 text transformer backbone."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.aux_hidden_state_layers: tuple[int, ...] = ()

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            int(config.hidden_size),
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.layers = nn.ModuleList(
            [
                MiniMaxM3DecoderLayer(
                    vllm_config,
                    prefix=maybe_prefix(prefix, f"layers.{i}"),
                )
                for i in range(int(config.num_hidden_layers))
            ]
        )
        self.norm = GemmaRMSNorm(
            int(config.hidden_size),
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_hidden_state_layers = tuple(layers)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)

        residual: torch.Tensor | None = None
        aux_states: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:
                aux_states.append(
                    hidden_states if residual is None else hidden_states + residual
                )
            hidden_states, residual = layer(positions, hidden_states, residual)

        if residual is not None:
            hidden_states = residual + hidden_states
        hidden_states = self.norm(hidden_states)
        if aux_states:
            return hidden_states, aux_states
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=int(self.config.num_local_experts),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping: list[tuple[str, str, int | str]] = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_proj", ".index_q_proj", "index_q"),
            (".qkv_proj", ".index_k_proj", "index_k"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        expert_params_mapping = self.get_expert_mapping()
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for raw_name, loaded_weight in weights:
            name = raw_name
            if "mtp." in name or "dspark." in name:
                continue

            # Remap HF MXFP8 & compressed-tensors NVFP4 suffixes to vLLM params.
            if name.endswith(".weight_scale_inv"):
                name = name[: -len(".weight_scale_inv")] + ".weight_scale"
                # Bitcast float8_e8m0fnu -> uint8 without numerical truncation.
                if loaded_weight.dtype != torch.uint8:
                    loaded_weight = loaded_weight.view(torch.uint8)
            elif ".block_sparse_moe.experts." in name:
                if name.endswith(".weight_packed"):
                    name = name[: -len(".weight_packed")] + ".weight"
                elif name.endswith(".weight_global_scale"):
                    name = name[: -len(".weight_global_scale")] + ".weight_scale_2"
                elif name.endswith(".input_global_scale"):
                    # W4A16 TPU NVFP4 MoE drops static input_global_scale placeholders.
                    continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if (".block_sparse_moe.experts." in name) and name not in params_dict:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped.endswith(".bias") and mapped not in params_dict:
                    continue
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(mapped)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped = name.replace(weight_name, param_name)
                    if mapped not in params_dict:
                        continue
                    param = params_dict[mapped]
                    param.weight_loader(
                        param,
                        loaded_weight,
                        mapped,
                        shard_id=expert_shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(mapped)
                    break
                else:
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    remapped = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped is None or remapped not in params_dict:
                        continue
                    param = params_dict[remapped]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(remapped)

        return loaded_params


class MiniMaxM3SparseForCausalLM(nn.Module, SupportsEagle3):
    """Text-only MiniMax-M3.1 causal LM on TPU."""

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MiniMaxM3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            int(config.vocab_size),
            int(config.hidden_size),
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(int(config.vocab_size))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.set_aux_hidden_state_layers(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return (3, 17, 31, 45, 59)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        del intermediate_tensors, kwargs
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


class MiniMaxM3SparseForConditionalGeneration(MiniMaxM3SparseForCausalLM):
    """Top-level HF architecture entry serving MiniMax-M3.1 text backbone on TPU.

    The HF checkpoint (`MiniMaxAI/MiniMax-M3.1-Flash`) wraps text weights under
    `language_model.*` alongside vision tower tensors. This class serves the
    text backbone cleanly under `--language-model-only`, stripping the
    `language_model.` prefix and skipping vision weights via
    `is_unused_checkpoint_weight` so HBM and safetensors IO stay minimal.
    """

    @staticmethod
    def is_unused_checkpoint_weight(weight_name: str) -> bool:
        return weight_name.startswith(_VISION_PREFIXES)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def _text_weights():
            for name, tensor in weights:
                if self.is_unused_checkpoint_weight(name):
                    continue
                if name.startswith("language_model."):
                    name = name[len("language_model.") :]
                yield name, tensor

        return super().load_weights(_text_weights())

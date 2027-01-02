# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Thin vLLM model entrypoint for GLM-Loop on TorchTPU.

Adapted from upstream vLLM PR #77220; changes for TPU:
* Delegates KV cache grouping to ``layers.get_glm_loop_kv_cache_groups`` to
  pair Full MLA + Indexer layers and isolate SWA layers under BLNHC.
* Delegates checkpoint remapping, visual skipping, and damp-gate validation to
  ``weights.py``.
* Selects the decoder backbone once at ``__init__`` via
  ``resolve_glm_loop_backbone_cls`` (defaulting to ``modeling_generic.GlmLoopModel``)
  so future ``models/glm_loop/experimental/`` execution plans can swap in
  specialized prefill/decode backbones without changing this entrypoint.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2MoE,
)
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping, SupportsPP
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheSpec

from vllm_torchtpu.models.glm_loop.layers import (
    GlmLoopLaterCycleDecoderLayer,
    GlmLoopLaterCycleMLAAttention,
    get_glm_loop_kv_cache_groups,
)
from vllm_torchtpu.models.glm_loop.layout import expand_glm_loop_config
from vllm_torchtpu.models.glm_loop.modeling_generic import (
    GlmLoopGenericModel,
    GlmLoopModel,
)
from vllm_torchtpu.models.glm_loop.weights import (
    load_glm_loop_weights,
    validate_glm_loop_loaded_weights,
)

__all__ = [
    "GlmLoopForCausalLM",
    "GlmLoopForConditionalGeneration",
    "GlmLoopGenericModel",
    "GlmLoopLaterCycleDecoderLayer",
    "GlmLoopLaterCycleMLAAttention",
    "GlmLoopModel",
    "resolve_glm_loop_backbone_cls",
]


def resolve_glm_loop_backbone_cls(vllm_config: VllmConfig) -> type[GlmLoopModel]:
    """Select the decoder backbone class for ``vllm_config``.

    Returns the generic linear bring-up backbone by default. Future
    ``models/glm_loop/experimental/`` model plans can select specialized
    backbones here without modifying ``GlmLoopForCausalLM``.
    """
    del vllm_config
    return GlmLoopModel


class GlmLoopForCausalLM(DeepseekV2ForCausalLM, SupportsKVCacheGrouping, SupportsPP):
    """Text-only GLM-Loop CausalLM with physical->logical weight remapping."""

    model_cls = GlmLoopModel
    _loaded_weights: set[str] | None

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        return get_glm_loop_kv_cache_groups(vllm_config, kv_cache_spec)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        expand_glm_loop_config(config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.use_mha = False
        self.fuse_qkv_a_proj = config.q_lora_rank is not None
        self.packed_modules_mapping = {
            "gate_up_proj": ["gate_proj", "up_proj"],
        }
        if self.fuse_qkv_a_proj:
            self.packed_modules_mapping["fused_qkv_a_proj"] = [
                "q_a_proj",
                "kv_a_proj_with_mqa",
            ]

        backbone_cls = (
            self.model_cls
            if self.model_cls is not GlmLoopModel
            else resolve_glm_loop_backbone_cls(vllm_config)
        )
        self.model = backbone_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self._loaded_weights = None
        self.set_moe_parameters()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        # Later-cycle slots share Cycle 0's MoE modules; count each once.
        unique_moe = {
            id(layer.mlp): layer.mlp
            for layer in self.model.layers
            if isinstance(layer.mlp, DeepseekV2MoE)
        }
        self.moe_mlp_layers = list(unique_moe.values())
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        if self.moe_mlp_layers:
            self.extract_moe_parameters(self.moe_mlp_layers[-1])

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        layout = cast(GlmLoopModel, self.model).loop_layout
        loaded = load_glm_loop_weights(self, weights, layout)
        prev = getattr(self, "_loaded_weights", None)
        if prev is None:
            self._loaded_weights = set(loaded)
        else:
            prev.update(loaded)
        return loaded

    def process_weights_after_loading(self) -> None:
        loaded = getattr(self, "_loaded_weights", None)
        if loaded is not None:
            self._loaded_weights = None
            layout = cast(GlmLoopModel, self.model).loop_layout
            validate_glm_loop_loaded_weights(layout, loaded)


class GlmLoopForConditionalGeneration(GlmLoopForCausalLM):
    """Day-0 text-only entrypoint for ``GlmLoopForConditionalGeneration`` checkpoints.

    Ignores ``model.visual.*`` weights and serves the full language backbone
    with ``--language-model-only`` or plain text prompts.
    """

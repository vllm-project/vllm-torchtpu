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
"""Qwen4Exp (Qwen3.8 Flash Next) text and multimodal models for TPU.

Follows the layer structure of upstream vllm/models/qwen4_exp/nvidia/model.py;
upstream enables Qwen4Exp only on CUDA and ROCm. Hyper-connections use the
upstream torch implementation in qwen4_exp.common; the sublayers reuse the GDN,
gated attention and sparse MoE layers that Qwen3.5 runs on TPU.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import torch
from torch import nn
from transformers import Qwen3NextConfig, Qwen4ExpConfig, Qwen4ExpTextConfig
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
    mrope_positions_factor,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    extract_layer_index,
    maybe_prefix,
)
from vllm.models.qwen4_exp.common.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.tokenizers.registry import cached_tokenizer_from_config

from vllm_torchtpu.models.qwen4_exp.ple import (
    PLEStateCache,
    Qwen4ExpPLELayer,
    Qwen4ExpPLETable,
)
from vllm_torchtpu.models.qwen4_exp.qsa import (
    Qwen4ExpQSAAttention,
    Qwen4ExpQSAIndexer,
)


def _mrope_positions_factor(vllm_config: VllmConfig) -> int:
    if hasattr(vllm_config, "speculative_config") and hasattr(
        vllm_config.model_config, "multimodal_config"
    ):
        return mrope_positions_factor(vllm_config)
    return 1


def _hc_config(vllm_config: VllmConfig) -> HyperConnectionConfig:
    config = cast(Qwen4ExpTextConfig, vllm_config.model_config.hf_text_config)
    # Qwen4Exp checkpoints store one hc_norm weight per element of the
    # hc_count * hidden_size stream, normalized per stream.
    return HyperConnectionConfig(
        hc_count=config.hc_count,
        hidden_size=config.hidden_size,
        params_dtype=torch.get_default_dtype(),
        hc_lowrank=config.hc_lowrank,
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=True,
    )


class Qwen4ExpDecoderLayer(nn.Module):
    """Attention and MoE sublayers, each wrapped by a gated hyper-connection.

    The residual is hc_count * hidden_size wide; hc_norm replaces the usual
    input and post-attention norms.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = cast(Qwen4ExpTextConfig, vllm_config.model_config.hf_text_config)
        layer_types = config.layer_types
        assert layer_types is not None
        layer_index = extract_layer_index(prefix)
        self.layer_type = layer_types[layer_index]

        # The Qwen3-Next layers read only fields the Qwen4Exp text config also
        # has; the transformers class just does not subclass Qwen3NextConfig.
        layer_config = cast(Qwen3NextConfig, config)
        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                layer_config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif self.layer_type == "indexed_attention":
            # The checkpoint's full_attention (QSA) layers; see config.py.
            self.self_attn = Qwen4ExpQSAAttention(
                config,
                model_config=vllm_config.model_config,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.self_attn",
                mrope_positions_factor=_mrope_positions_factor(vllm_config),
            )
        else:
            raise ValueError(f"Unsupported Qwen4Exp layer type {self.layer_type!r}")

        # ple_layer_ids is one-indexed; each PLE layer's hash layout follows
        # its rank among them. Its state shares this layer's GDN state spec
        # (config.py admits PLE only on GDN layers).
        ple_layer_ids = config.ple_layer_ids or []
        if layer_index + 1 in ple_layer_ids:
            self.ple: Qwen4ExpPLELayer | None = Qwen4ExpPLELayer(
                config,
                sorted(set(ple_layer_ids)).index(layer_index + 1),
                vllm_config.quant_config,
                prefix=f"{prefix}.ple",
            )
            self.ple_cache: PLEStateCache | None = PLEStateCache(
                prefix=f"{prefix}.ple",
                vllm_config=vllm_config,
                state_spec_layer=self.linear_attn,
                window_shape=(
                    self.ple.conv_state_len,
                    config.hidden_size * config.hc_count,
                ),
                window_dtype=self.ple.conv1d.weight.dtype,
                context_len=self.ple.ple_embedding.ngram_size - 1,
                eos_token_id=self.ple.ple_embedding.eos_token_id,
            )
        else:
            self.ple = None
            self.ple_cache = None

        self.mlp = Qwen3NextSparseMoeBlock(vllm_config, prefix=f"{prefix}.mlp")
        hc_config = _hc_config(vllm_config)
        self.attn_hyper_connection = GatedResidual(hc_config)
        self.mlp_hyper_connection = GatedResidual(hc_config)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.ple is not None:
            assert self.ple_cache is not None
            if input_ids is None:
                raise ValueError("Qwen4Exp n-gram PLE needs the input token ids.")
            ple_inputs, prev_windows = self.ple_cache.read(hidden_states, input_ids)
            ple_out = self.ple(hidden_states, ple_inputs, prev_windows)
            self.ple_cache.write(ple_inputs, prev_windows, ple_out)
            hidden_states = hidden_states + ple_out.output
        block_input, residuals = self.attn_hyper_connection.mix(hidden_states)
        if self.layer_type == "linear_attention":
            block_output = self.linear_attn(hidden_states=block_input)
        else:
            block_output = self.self_attn(
                positions=positions, hidden_states=block_input
            )
        hidden_states = self.attn_hyper_connection.combine(block_output, residuals)

        block_input, residuals = self.mlp_hyper_connection.mix(hidden_states)
        block_output = self.mlp(block_input)
        return self.mlp_hyper_connection.combine(block_output, residuals)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is [3, seq_len] under M-RoPE and [seq_len] for text-only.
        "positions": -1,
        "inputs_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast(Qwen4ExpTextConfig, vllm_config.model_config.hf_text_config)
        self.hc_count = config.hc_count
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            Qwen4ExpDecoderLayer(vllm_config, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        # Reduces the hc_count streams to the single stream fed to lm_head.
        # It only mixes, so it has no block_inject_weight.
        self.hyper_connection_mixer = GatedResidual(
            _hc_config(vllm_config), use_combine=False
        )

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
        hidden_states = inputs_embeds.repeat(1, self.hc_count)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, input_ids)
        hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
        return hidden_states


class Qwen4ExpForCausalLM(nn.Module, HasInnerState, IsHybrid):
    """Text-only Qwen4Exp on TPU."""

    requires_raw_input_tokens = True

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    # Qwen3.5's mapping fuses the split GDN, attention and shared-expert
    # projections that Qwen4Exp checkpoints use as well.
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={
            # PLE hash statistics, which upstream skips as well.
            "hashstats_": None,
            "token_lookup": None,
        },
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "mtp.": None,
        },
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        finalize_ple_on_load: bool = True,
    ) -> None:
        super().__init__()
        config = cast(Qwen4ExpTextConfig, vllm_config.model_config.hf_text_config)
        self._finalize_ple_on_load = finalize_ple_on_load
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4Exp on TPU does not support PP")
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        config = cast(Qwen4ExpTextConfig, vllm_config.model_config.hf_text_config)
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def finalize_ple_weights(self) -> None:
        """Chunk large PLE tables once all checkpoint shards have been loaded."""
        for module in self.modules():
            if isinstance(module, Qwen4ExpPLETable):
                module.finalize_weights()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper
        modules = list(self.modules())
        if not any(isinstance(module, Qwen4ExpPLELayer) for module in modules):
            # The checkpoint keeps its PLE weights when ple_layer_ids is
            # overridden to [].
            mapper = mapper | WeightsMapper(orig_to_new_substr={".ple.": None})
        if not any(isinstance(module, Qwen4ExpQSAIndexer) for module in modules):
            # Within dense_max_model_len QSA is dense attention (see
            # Qwen4ExpQSAAttention) and needs no indexer.
            mapper = mapper | WeightsMapper(
                orig_to_new_substr={".self_attn.indexer.": None}
            )
        loaded = AutoWeightsLoader(self).load_weights(weights, mapper=mapper)
        if self._finalize_ple_on_load:
            self.finalize_ple_weights()
        return loaded


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
):
    """Qwen3-VL vision tower backed by the TPU Qwen4Exp language model."""

    requires_raw_input_tokens = True

    # Keep `"mtp.": None` out of the class-level mapper so DefaultModelLoader's
    # mm-encoder-only shard filter classifies LM keys cleanly, while
    # is_unused_checkpoint_weight drops MTP shards and unused tensors as well.
    hf_to_vllm_mapper = Qwen3VLForConditionalGeneration.hf_to_vllm_mapper

    packed_modules_mapping = (
        Qwen3_5ForConditionalGeneration.packed_modules_mapping
        | Qwen4ExpForCausalLM.packed_modules_mapping
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = cast(Qwen4ExpConfig, vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        self.mm_encoder_only = multimodal_config.mm_encoder_only

        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual: nn.Module = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        deepstack_indexes = getattr(
            config.vision_config, "deepstack_visual_indexes", None
        )
        if (
            not self.language_model_only
            and bool(deepstack_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        ):
            raise NotImplementedError(
                "Qwen4Exp on TPU does not support deepstack_visual_indexes yet."
            )
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
                finalize_ple_on_load=False,
            )

        lm_modules = (
            []
            if isinstance(self.language_model, StageMissingLayer)
            else list(self.language_model.modules())
        )
        self._has_ple = any(isinstance(m, Qwen4ExpPLELayer) for m in lm_modules)
        self._has_qsa_indexer = any(
            isinstance(m, Qwen4ExpQSAIndexer) for m in lm_modules
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            self.language_model_only
            and multimodal_embeddings is not None
            and len(multimodal_embeddings) > 0
        ):
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings."
            )
        # Delegate to Qwen3_5ForConditionalGeneration so TPU's static
        # _merge_multimodal_embeddings patch in vllm.model_executor.models.qwen3_5
        # handles the merge without dynamic nonzero() compiles.
        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4Exp on TPU does not support PP")
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Drop unused shards and tensors before reading them from storage."""
        if self.mm_encoder_only:
            return not name.startswith("model.visual.")
        if name.startswith("mtp.") or "hashstats_" in name or "token_lookup" in name:
            return True
        if self.language_model_only and name.startswith("model.visual."):
            return True
        if not self._has_ple and ".ple." in name:
            return True
        return not self._has_qsa_indexer and ".self_attn.indexer." in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        drop_prefixes: dict[str, str | None] = {"mtp.": None}
        if self.language_model_only:
            drop_prefixes["model.visual."] = None
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_prefix=drop_prefixes
        )
        loaded = AutoWeightsLoader(self).load_weights(weights, mapper=mapper)
        if not isinstance(self.language_model, StageMissingLayer):
            self.language_model.finalize_ple_weights()
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

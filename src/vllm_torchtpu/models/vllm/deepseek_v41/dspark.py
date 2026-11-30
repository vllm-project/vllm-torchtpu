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
"""DSpark speculative draft model for DeepSeek-V4.1 on TPU."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from copy import copy
from typing import cast

import torch
import torch.nn as nn
from torch import Tensor
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.deepseek_v41.nvidia import dspark as upstream_dspark
from vllm.models.deepseek_v41.nvidia import model as upstream
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

from .attention import DeepseekV41Attention
from .model import (
    DeepseekV41DecoderLayer,
    collapse,
    finalize_mhc_broadcast_weights,
    get_mhc_post_op,
    mhc_post,
    populate_moe_parameters,
    resolve_draft_target_layers,
    validate_draft_tp,
)

type ContextSlotMeta = Tensor | AttentionMetadata | None
_DEFAULT_DSPARK_LAYERS: int = 3


def _insert_context_kv(
    attn: DeepseekV41Attention,
    kv_latent: Tensor,
    positions: Tensor,
    slot_meta: ContextSlotMeta,
) -> None:
    """Write target-derived context KV into ``attn.swa_cache_layer`` (placeholder).

    Intentionally a no-op: the SWA KV-cache layout, slot mapping, trailing-window
    filtering, and write op are owned (and tested) by the DeepSeek-V4.1 KV cache
    design / attention PRs. DSpark keeps the call site so only this body changes.

    TODO: Rotate ``kv_latent`` with ``attn.rotate`` and scatter the trailing
    ``attn.window_size`` positions into ``attn.swa_cache_layer`` through the
    SWA cache write API once the DeepSeek-V4.1 KV cache design PR lands.
    """
    del attn, kv_latent, positions, slot_meta


class DSparkDeepseekV41Model(nn.Module):
    """Three-layer non-causal SWA speculative draft backbone for DeepSeek-V4.1."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        spec_config = vllm_config.speculative_config
        assert spec_config is not None and spec_config.draft_model_config is not None
        hf_config = spec_config.draft_model_config.hf_config
        quant_config = vllm_config.quant_config
        hidden_size: int = hf_config.hidden_size
        num_backbone_layers: int = hf_config.num_hidden_layers
        raw_mtp_layers = getattr(hf_config, "n_mtp_layers", None)
        if raw_mtp_layers is None:
            raw_mtp_layers = getattr(hf_config, "num_nextn_predict_layers", None)
        num_mtp_layers = (
            _DEFAULT_DSPARK_LAYERS if raw_mtp_layers is None else int(raw_mtp_layers)
        )
        if num_mtp_layers <= 0:
            raise ValueError(
                f"DSpark draft requires at least 1 MTP layer, got {num_mtp_layers}."
            )

        self.config = hf_config
        self.hidden_size = hidden_size
        self.hc_mult: int = hf_config.hc_mult
        self.hc_eps: float = hf_config.hc_eps
        self.rms_norm_eps: float = hf_config.rms_norm_eps
        self.num_hidden_layers = num_backbone_layers
        self.start_layer = 0
        self.end_layer = num_mtp_layers
        target_layer_ids, _ = resolve_draft_target_layers(hf_config)
        if not target_layer_ids:
            raise ValueError(
                "DSpark draft config requires non-empty target layer IDs "
                "(dspark_target_layer_ids, target_layer_ids, "
                "dflash_config.target_layer_ids, or eagle_aux_hidden_state_layer_ids)."
            )
        self.target_layer_ids: tuple[int, ...] = target_layer_ids
        self.num_dspark_layers = num_mtp_layers
        self.embed_tokens: nn.Module | None = None

        # Rebind draft hf_config onto a shallow VllmConfig copy without mutating
        # the caller's target config; DeepseekV41MoE selects dspark_* expert
        # counts for layer indices >= num_hidden_layers.
        draft_model_config = copy(vllm_config.model_config)
        draft_vllm_config = copy(vllm_config)
        draft_model_config.hf_config = hf_config
        if isinstance(draft_model_config, ModelConfig):
            draft_model_config.model_arch_config = (
                draft_model_config.get_model_arch_config()
            )
        draft_vllm_config.model_config = draft_model_config

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        topk_buffer = torch.empty(max_tokens, hf_config.index_topk, dtype=torch.int32)
        self.topk_indices_buffer = topk_buffer

        with (
            set_default_torch_dtype(cast(torch.dtype, vllm_config.model_config.dtype)),
            set_current_vllm_config(draft_vllm_config),
        ):
            proj_in_dim = hidden_size * len(self.target_layer_ids)
            self.main_proj = ReplicatedLinear(
                proj_in_dim,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=maybe_prefix(prefix, "main_proj"),
            )
            self.main_norm = RMSNorm(hidden_size, eps=hf_config.rms_norm_eps)
            draft_layers = [
                DeepseekV41DecoderLayer(
                    draft_vllm_config,
                    maybe_prefix(prefix, f"layers.{num_backbone_layers + idx}"),
                    topk_buffer,
                )
                for idx in range(num_mtp_layers)
            ]
            self.layers = nn.ModuleList(draft_layers)
            self.norm = RMSNorm(hidden_size, hf_config.rms_norm_eps)
            vocab_size: int = hf_config.vocab_size
            draft_vocab_size = getattr(hf_config, "draft_vocab_size", None)
            if draft_vocab_size is not None and int(draft_vocab_size) != vocab_size:
                # TODO: Wire ParallelLMHead(draft_vocab_size),
                # LogitsProcessor(draft_vocab_size), has_own_lm_head, and d2t
                # remapping if pruned-vocab DeepSeek-V4.1 drafts ship.
                raise NotImplementedError(
                    "DSparkDeepseekV41Model supports full-vocab drafts only "
                    f"(vocab_size={vocab_size}), got "
                    f"draft_vocab_size={draft_vocab_size}."
                )
            markov_rank: int = hf_config.dspark_markov_rank
            self.markov_head = DSparkMarkovHead(
                vocab_size,
                vocab_size,
                markov_rank,
                prefix=maybe_prefix(prefix, "markov_head"),
            )
            self.confidence_head: DSparkConfidenceHead | None = (
                DSparkConfidenceHead(
                    hidden_size + markov_rank,
                    prefix=maybe_prefix(prefix, "confidence_head"),
                )
                if getattr(hf_config, "enable_confidence_head", True)
                else None
            )

        num_spec = int(spec_config.num_speculative_tokens)
        query_block_size = int(vllm_config.num_lookahead_tokens)
        self.query_block_size = query_block_size
        for layer in cast(Iterable[DeepseekV41DecoderLayer], self.layers):
            if (
                query_block_size > layer.attn.window_size
                or num_spec + 1 > layer.attn.window_size
            ):
                raise ValueError(
                    f"DSpark block (query_block_size={query_block_size}, "
                    f"num_spec={num_spec}) exceeds sliding window "
                    f"({layer.attn.window_size})."
                )
            layer.attn.non_causal_multi_token_decode = True
            layer.attn.dspark_block_size = query_block_size

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def combine_hidden_states(self, aux_hidden_states: Tensor) -> Tensor:
        return self.main_norm(self.main_proj(aux_hidden_states))

    def finalize_mhc_broadcast_weights(self) -> None:
        finalize_mhc_broadcast_weights(self.layers, self.start_layer, self.end_layer)

    @property
    def mhc_post_op(self) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
        # Scanned by tpu_runner._prebuild_module_ops to register the Pallas op
        # under the active mesh before torch.compile tracing.
        return get_mhc_post_op()

    def precompute_and_store_context_kv(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContextSlotMeta] | None = None,
    ) -> Tensor:
        """Project target aux hidden states ``[T, K*D]`` into draft SWA KV."""
        main_hidden = self.combine_hidden_states(hidden_states)
        for idx, layer in enumerate(
            cast(Iterable[DeepseekV41DecoderLayer], self.layers)
        ):
            kv_latent = layer.attn.project_context_kv(main_hidden)
            slot_meta = None if kv_caches is None else kv_caches[idx]
            _insert_context_kv(layer.attn, kv_latent, positions, slot_meta)
        return main_hidden

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        hidden: Tensor = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual: Tensor | None = None
        post_mix: Tensor | None = None
        res_mix: Tensor | None = None
        pre_mix: Tensor | None = None
        for raw_layer in self.layers:
            layer = cast(DeepseekV41DecoderLayer, raw_layer)
            hidden, residual, post_mix, res_mix, pre_mix, _ = layer(
                hidden, positions, input_ids, pre_mix, post_mix, res_mix, residual
            )
        assert (
            residual is not None
            and post_mix is not None
            and res_mix is not None
            and pre_mix is not None
        )
        return collapse(mhc_post(hidden, residual, post_mix, res_mix), pre_mix)


class DSparkDeepseekV41ForCausalLM(
    upstream_dspark.DSparkDeepseekV4ForCausalLM,
    upstream.DeepseekV4MixtureOfExperts,
):
    """Registry entry for ``architectures=["DSparkV41DraftModel"]`` on TPU."""

    owns_context_kv = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        validate_draft_tp(vllm_config)
        assert vllm_config.speculative_config is not None
        draft_model_config = vllm_config.speculative_config.draft_model_config
        assert draft_model_config is not None
        self.draft_model_config = draft_model_config
        self.config = draft_model_config.hf_config
        self.parallel_config = vllm_config.parallel_config
        self.quant_config = vllm_config.quant_config
        self.linear_scale_name = "weight_scale_inv"
        self.pad_shared_expert = (
            isinstance(self.quant_config, Fp8Config)
            and self.quant_config.weight_block_size is not None
        )
        # pyrefly: ignore[bad-override-mutable-attribute]
        self.model: DSparkDeepseekV41Model = DSparkDeepseekV41Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # pyrefly: ignore[bad-override-mutable-attribute]
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        populate_moe_parameters(
            self, self.model.layers, self.parallel_config, self.config
        )

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    # pyrefly: ignore[bad-override]
    def precompute_and_store_context_kv(
        self,
        context_states: Tensor,
        context_positions: Tensor,
        context_slot_mappings: Sequence[ContextSlotMeta] | None = None,
    ) -> Tensor:
        return self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def map_draft_to_target(self, draft_ids: Tensor) -> Tensor:
        return draft_ids.to(torch.int32)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Skip non-``mtp.*`` target and vision checkpoint weights before fetch."""
        return self._remap_dspark_name(name) is None

    def _remap_dspark_name(self, name: str) -> str | None:
        if name.endswith("ffn.gate.bias_vl"):
            return None
        mapped = super()._remap_dspark_name(name)
        if (
            mapped is not None
            and mapped.startswith("model.layers.")
            and int(mapped.split(".", 3)[2]) >= len(self.model.layers)
        ):
            return None
        return mapped

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        with torch.no_grad():
            loaded = super().load_weights(weights)
        self.process_weights_after_loading()
        return loaded

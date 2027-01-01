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
"""GLM-5.4 MTP drafter decoupling physical layer 78 from logical 106 layers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import torch
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.deepseek_mtp import DeepSeekMTP

from vllm_torchtpu.layers.adapter.dp_vocab_parallel import configure_glm_loop_top_tokens


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "hidden_states": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopMTP(DeepSeekMTP):
    """GLM-5.4 MTP5 drafter reusing DeepSeekMTP + #4721 TPU MTP5 optimizations.

    ``SpeculativeConfig.hf_config_override`` restores ``num_hidden_layers`` on
    ``draft_model_config.hf_config`` to the physical decoder layer count (78),
    so ``mtp_start_layer_idx == 78`` loads ``model.language_model.layers.78.*``
    while consuming hidden states from the target's final logical layer (105).
    Exposes ``set_skip_topk`` and ``topk_indices_buffer`` via ``DeepSeekMTP``
    so ``eagle3.py`` and ``MtpLoopStepModel`` run IndexShare MTP5 verbatim.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        resolved_prefix = prefix or "mtp"
        # Set self.prefix before super().__init__ so both DeepSeekMTP's and
        # GlmLoopMTP's @support_torch_compile wrappers receive a deterministic
        # compile_prefix for persistent on-disk caching and peer replay.
        object.__setattr__(self, "prefix", resolved_prefix)
        # Target model_config has expanded 106 layers (logical slots 0..105);
        # physical MTP layer 78 would collide with target logical slot 78 in
        # vLLM's shared static_forward_context if prefix="" is used. Namespace
        # the draft attention/indexer registrations under "mtp" (while keeping
        # nn.Module weight names under model.layers.78.* for load_weights).
        super().__init__(
            vllm_config=replace(vllm_config, model_config=draft_model_config),
            prefix=resolved_prefix,
        )
        configure_glm_loop_top_tokens(
            getattr(self.model, "logits_processor", None), vllm_config, draft=True
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        positions_1d = positions[0] if positions.ndim == 2 else positions
        return super().forward(
            input_ids=input_ids,
            positions=positions_1d,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    @staticmethod
    def _normalize_weight_name(name: str) -> str:
        if name.startswith("model.language_model."):
            name = "model." + name[len("model.language_model.") :]
        if ".self_attn.indexers_proj." in name:
            name = name.replace(
                ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
            )
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def _filtered():
            for name, tensor in weights:
                if (
                    name.startswith("model.visual.")
                    or name.startswith("visual.")
                    or name.startswith("loop_region_gate_")
                ):
                    continue
                yield self._normalize_weight_name(name), tensor

        return super().load_weights(_filtered())

    def process_weights_after_loading(self) -> None:
        from vllm_torchtpu.layers.adapter.cp_mla_attention import prebuild_dcp_mla_ops
        from vllm_torchtpu.layers.adapter.ir_ops import precast_rms_norm_weights_to_fp32

        precast_rms_norm_weights_to_fp32(self)
        kv_lora_rank = getattr(self.config, "kv_lora_rank", 512)
        if kv_lora_rank is not None:
            prebuild_dcp_mla_ops(int(kv_lora_rank))

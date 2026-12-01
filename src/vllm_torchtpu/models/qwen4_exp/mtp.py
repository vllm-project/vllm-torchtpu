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
"""Qwen4Exp MTP (Multi-Token Predictor) draft model for TPU.

Follows upstream vllm/models/qwen4_exp/nvidia/mtp.py: one more QSA decoder
layer that starts from the target's ``hc_count`` residual streams. The token
embedding (``fc_embedding``) is added to every stream of the projected
residual (``fc_hidden``), the layer runs without PLE, and the forward returns
``(mixed [T, H], streams [T, hc_count * H])``: the mixed state feeds the LM
head and the streams feed the next draft step.

Unlike upstream, the draft takes its embeddings and LM head from the target,
keeps the checkpoint's ``mtp.layers.0`` prefix so the checkpoint's
quantization ignore list applies to it as written, and builds one MTP layer
(TPUQwen4ExpConfig rejects checkpoints that declare another head shape).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models.qwen4_exp.common.hyperconnection import GatedResidual

from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.model import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForCausalLM,
    hc_config,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from transformers import Qwen4ExpTextConfig
    from vllm.config import VllmConfig


def _mtp_parameter_name(name: str) -> str | None:
    """The Qwen4ExpMTP parameter a checkpoint tensor loads into, or None.

    Only the checkpoint's ``mtp.`` subtree belongs to the draft.
    """
    for wrapper in ("model.language_model.", "language_model.", "model."):
        if name.startswith(wrapper):
            name = name.removeprefix(wrapper)
            break
    if not name.startswith("mtp."):
        return None
    return f"model.{name.removeprefix('mtp.')}"


def _parameter_storage_key(
    param: torch.Tensor,
) -> tuple[int, int, tuple[int, ...], torch.dtype]:
    """Identifies a parameter's underlying tensor storage for alias dedup."""
    return (
        param.untyped_storage().data_ptr(),
        int(param.storage_offset()),
        tuple(param.shape),
        param.dtype,
    )


class Qwen4ExpMultiTokenPredictor(nn.Module):
    """The MTP head: input fusion, one QSA decoder layer, and the HC mix."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        quant_config = vllm_config.quant_config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            self.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        # Replicated, where upstream is column-parallel: the two [H, H]
        # projections are small, and a replicated layer needs no all-gather.
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc_embedding"),
        )
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc_hidden"),
        )
        self.layers = nn.ModuleList(
            [
                Qwen4ExpDecoderLayer(
                    vllm_config,
                    prefix=maybe_prefix(prefix, "layers.0"),
                    layer_type="indexed_attention",
                    enable_ple=False,
                )
            ]
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config(vllm_config), use_combine=False
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs one draft step.

        ``hidden_states`` is [T, hc_count * H]: the target's residual streams
        on the first step, this forward's second output afterwards.
        """
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        streams = self.fc_hidden(
            self.pre_fc_norm_hidden(hidden_states).view(
                hidden_states.shape[0], self.hc_count, self.hidden_size
            )
        )
        # As upstream's hc_combine without an injection: add in fp32, then
        # cast back to the activation dtype.
        streams = (
            (streams.float() + embedding.float().unsqueeze(-2))
            .to(streams.dtype)
            .flatten(-2)
        )
        streams = self.layers[0](positions, streams, input_ids=None)
        mixed, _ = self.hyper_connection_mixer.mix(streams)
        return mixed, streams


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class Qwen4ExpMTP(nn.Module):
    """Qwen4Exp MTP draft model for TPU.

    Has no class-level ``hf_to_vllm_mapper`` on purpose. The target and the
    draft are loaded with one quantization config, and vLLM applies the
    renames of a model class's mapper to that config's ignore list. A
    ``mtp.`` to ``model.`` rename there would stop the list from matching the
    draft's ``mtp.`` prefixed layers, and its BF16 projections would load as
    FP8.
    """

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = (
        Qwen4ExpForCausalLM.packed_modules_mapping
    )
    # Eagle3Proposer shares the target's modules with the draft.
    has_own_embed_tokens: ClassVar[bool] = False
    has_own_lm_head: ClassVar[bool] = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        # Read by the plugin's compile_prefix patch (vllm_torchtpu/__init__.py):
        # the draft gets its own compile-cache folder, with the same name on
        # every start.
        self.prefix = prefix or "mtp"
        config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = Qwen4ExpMultiTokenPredictor(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mtp"),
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
        hidden_states: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mixed [T, H], streams [T, hc_count * H]).

        Every draft step runs the one MTP layer, so ``spec_step_idx`` selects
        nothing.
        """
        del spec_step_idx
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4ExpMTP on TPU does not support PP.")
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds=inputs_embeds
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        del spec_step_idx
        return self.logits_processor(self.lm_head, hidden_states)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Lets the loader skip the target's tensors without reading them."""
        return _mtp_parameter_name(name) is None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        ignored: dict[str, str | None] = {
            # Some checkpoints store block_inject_weight even with use_combine=False.
            "hyper_connection_mixer.block_inject_weight": None,
        }
        has_indexer = any(
            isinstance(module, Qwen4ExpAttention) and module.indexer is not None
            for module in self.model.layers[0].modules()
        )
        if not has_indexer:
            # Within dense_max_model_len QSA is dense attention (see
            # Qwen4ExpAttention) and needs no indexer.
            ignored[".self_attn.indexer."] = None
        mapper = Qwen3_5Model.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr=ignored
        )
        loaded = AutoWeightsLoader(self).load_weights(
            (
                (parameter, weight)
                for name, weight in weights
                if (parameter := _mtp_parameter_name(name)) is not None
            ),
            mapper=mapper,
        )
        if not loaded:
            # Uninitialized weights would still draft, only never get accepted.
            raise ValueError("The checkpoint has no mtp.* weights for Qwen4ExpMTP.")
        # Block-quantized FP8 linears register weight_scale and weight_scale_inv
        # over the same underlying storage; satisfy aliased names together.
        owned_params = {
            f"model.{name}": param
            for name, param in self.model.named_parameters()
            if not name.startswith("embed_tokens.")
        }
        loaded_storage = {
            _parameter_storage_key(owned_params[name])
            for name in loaded
            if name in owned_params
        }
        missing = sorted(
            name
            for name, param in owned_params.items()
            if name not in loaded
            and _parameter_storage_key(param) not in loaded_storage
        )
        if missing:
            raise ValueError(f"Missing Qwen4ExpMTP checkpoint parameters: {missing}.")
        return loaded

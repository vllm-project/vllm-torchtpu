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
"""Config checks for the TPU Qwen4Exp text model."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from vllm.model_executor.models.config import Qwen4ExpForCausalLMConfig

from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.gdn_pool_layout import unified_kv_layout_enabled_for_architecture
from vllm_torchtpu.utils import dp_engines_in_lockstep

if TYPE_CHECKING:
    from transformers import Qwen4ExpTextConfig
    from vllm.config import SpeculativeConfig, VllmConfig


def _verify_mtp_runtime(
    vllm_config: VllmConfig, spec_config: SpeculativeConfig
) -> None:
    """Admits the speculative runtime settings that Qwen4ExpMTP supports."""
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    if spec_config.method != "mtp":
        raise NotImplementedError(
            "Qwen4Exp on TPU supports speculative decoding only with "
            f"method='mtp', got {spec_config.method!r}."
        )
    # Qwen4ExpMTP loads only the checkpoint's mtp.* tensors and takes its
    # embeddings and LM head from the target. Eagle3Proposer loads such a
    # draft only at the target's tensor parallel size. vLLM has resolved an
    # unset draft TP to the target's by now.
    draft_tp = spec_config.draft_tensor_parallel_size
    if draft_tp not in (None, parallel_config.tensor_parallel_size):
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU needs draft_tensor_parallel_size == "
            f"tensor_parallel_size ({parallel_config.tensor_parallel_size}), "
            f"got {draft_tp}."
        )
    draft_config = spec_config.draft_model_config
    # mtp.py builds the head from the target's model config, so its weights
    # must come from the target's checkpoint. model_weights names that
    # checkpoint when vLLM streams it and keeps a local copy of the config
    # in model. The check is by location and does not compare revisions.
    draft_checkpoint = draft_config.model_weights or draft_config.model
    target_checkpoint = model_config.model_weights or model_config.model
    if draft_checkpoint != target_checkpoint:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU takes the MTP head from the target's "
            f"checkpoint ({target_checkpoint!r}), got {draft_checkpoint!r}; "
            "leave 'model' out of the speculative config."
        )
    # Eagle3Proposer builds the draft from a copy of the target's VllmConfig,
    # so the draft gets the target's quantization config.
    if draft_config.quantization != model_config.quantization:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU loads the draft with the target's "
            f"quantization ({model_config.quantization!r}), got "
            f"{draft_config.quantization!r} for the draft."
        )
    if dp_engines_in_lockstep(parallel_config):
        # Idle ranks replay the draft step, and that replay does not feed
        # the draft the residual streams it takes (see mtp.py). Unlocking
        # lockstep also requires wider dummy draft tensors (hc_count * H) and
        # MixtureOfExperts mixin support on Qwen4ExpMTP.
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support data-parallel engines "
            "coupled by expert parallelism yet."
        )
    if vllm_config.kv_transfer_config is not None:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support KV transfer yet."
        )
    if draft_config.hf_config.to_dict().get("index_share_for_mtp_iteration", False):
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support index_share_for_mtp_iteration yet."
        )


def _verify_mtp_head_shape(text_config: Qwen4ExpTextConfig) -> None:
    """Admits the single-layer QSA MTP head shape built by mtp.py."""
    # The fields below are extras of the released config.json, so a checkpoint
    # may omit them, apart from the layer count.
    text_dict = text_config.to_dict()
    num_layers = text_dict.get("mtp_num_hidden_layers")
    if num_layers is None:
        num_layers = text_dict.get("num_nextn_predict_layers")
    if num_layers != 1:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU needs a checkpoint with one MTP layer, got "
            f"mtp_num_hidden_layers={num_layers!r}."
        )
    if text_dict.get("mtp_use_dedicated_embeddings", False):
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support mtp_use_dedicated_embeddings."
        )
    head = text_dict.get("mtp") or {}
    layer_types = head.get("layer_types")
    # full_attention is the checkpoint's name for a QSA layer, and
    # indexed_attention the one transformers gives it.
    if layer_types is not None and tuple(layer_types) not in (
        ("full_attention",),
        ("indexed_attention",),
    ):
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU supports one QSA MTP layer, got "
            f"mtp.layer_types={list(layer_types)}."
        )
    source_layer = head.get("mtp_use_hidden_state_from_layer")
    if source_layer is not None:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU feeds the draft the last layer's state, got "
            f"mtp.mtp_use_hidden_state_from_layer={source_layer!r}."
        )
    rope_theta = head.get("rope_theta")
    target_rope_theta = (text_config.rope_parameters or {}).get("rope_theta")
    if rope_theta is not None and rope_theta != target_rope_theta:
        raise NotImplementedError(
            f"Qwen4Exp MTP on TPU uses the target's rope_theta "
            f"({target_rope_theta}), got mtp.rope_theta={rope_theta}."
        )


class TPUQwen4ExpConfig(Qwen4ExpForCausalLMConfig):
    """Upstream Qwen4Exp checks, plus the features the TPU model lacks yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen4ExpForCausalLMConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        text_config = cast("Qwen4ExpTextConfig", model_config.hf_text_config)
        parallel_config = vllm_config.parallel_config
        # Each PLE layer keeps its state in a unified-pool block of its GDN
        # layer's spec (see Qwen4ExpPLELayer; transformers admits PLE only on
        # linear_attention layers). Hybrid KV grouping also assumes the unified
        # pool, since the per-layer path sizes blocks with vLLM's 1.5x rule.
        has_ple = bool(text_config.ple_layer_ids)
        spec_config = vllm_config.speculative_config
        layer_types = text_config.layer_types or ()
        is_mtp = spec_config is not None and spec_config.method == "mtp"
        has_hybrid_kv = "linear_attention" in layer_types and (
            "indexed_attention" in layer_types or is_mtp
        )
        # The MTP head is one more QSA layer (see _verify_mtp_head_shape).
        has_sparse_qsa = (
            text_config.indexer_budget is not None
            and model_config.max_model_len > text_config.indexer_budget
            and ("indexed_attention" in layer_types or is_mtp)
        )
        if (
            has_ple or has_hybrid_kv
        ) and not unified_kv_layout_enabled_for_architecture(model_config.architecture):
            raise NotImplementedError(
                "Qwen4Exp hybrid/PLE KV cache requires the unified KV pool; "
                "unset TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
            )
        if (has_ple or has_sparse_qsa) and unified_block_major_enabled(vllm_config):
            raise NotImplementedError(
                "Qwen4Exp PLE/QSA does not support block-major unified KV pools; "
                "unset VLLM_TPU_BLOCK_MAJOR_KV."
            )
        # transformers (>=5.18, see pyproject.toml) labels the checkpoint's
        # full_attention (QSA) layers indexed_attention.
        unsupported_layer_types = sorted(
            set(text_config.layer_types or ())
            - {"linear_attention", "indexed_attention"}
        )
        if unsupported_layer_types:
            raise NotImplementedError(
                f"Qwen4Exp layer types {unsupported_layer_types} are not "
                "supported on TPU yet."
            )
        if spec_config is not None:
            _verify_mtp_runtime(vllm_config, spec_config)
            _verify_mtp_head_shape(text_config)
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "Qwen4Exp on TPU requires pipeline_parallel_size=1."
            )
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp hyper-connections do not support sequence-parallel "
                "MoE; unset TPU_MOE_SEQUENCE_PARALLEL."
            )
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp on TPU does not support context parallelism yet."
            )

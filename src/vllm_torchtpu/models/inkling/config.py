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
"""Config checks for the TPU Inkling text model.

Imported by ``register()``, so it imports neither torch nor transformers at
module level. The HF config classes are vLLM's (``vllm/models/inkling/
configs.py``, registered for ``model_type: inkling_mm_model``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# vLLM's name for the checkpoint's ModelOpt NVFP4 hf_quant_config.json.
MODELOPT_NVFP4 = "modelopt_fp4"


def local_kv_heads(num_kv_heads: int, tp_size: int) -> int:
    """KV heads per rank: whole heads, or one head replicated past TP."""
    return max(1, num_kv_heads // tp_size)


class TPUInklingConfig(VerifyAndUpdateConfig):
    """Rejects or turns off what the TPU Inkling model does not support."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        _check_features(vllm_config)
        _check_parallelism(vllm_config)
        quantization = vllm_config.model_config.quantization
        if quantization not in (None, MODELOPT_NVFP4):
            raise NotImplementedError(
                "Inkling on TPU serves the checkpoint's ModelOpt NVFP4 experts "
                f"(or bf16 ones), got quantization={quantization!r}; run without "
                "--quantization."
            )
        text_config = vllm_config.model_config.hf_text_config
        # vLLM counts the attention layers of a hybrid model from layer_types.
        local = set(text_config.local_layer_ids)
        text_config.layer_types = [
            "sliding_attention" if i in local else "full_attention"
            for i in range(text_config.num_hidden_layers)
        ]
        cache_config = vllm_config.cache_config
        # The conv states live in per-layer runner slots (InklingConvState),
        # which a prefix-cache hit cannot restore.
        if cache_config.enable_prefix_caching:
            logger.warning(
                "Inkling on TPU does not support prefix caching; turning it "
                "off. Pass --no-enable-prefix-caching to silence this."
            )
            cache_config.enable_prefix_caching = False
        # Windows are set per layer (None on the global layers); Attention
        # falls back to `cache_config.sliding_window` and would window them.
        cache_config.sliding_window = None


def _check_features(vllm_config: VllmConfig) -> None:
    # register() imports this module and must not import torch.
    import torch

    from vllm_torchtpu.gdn_pool_layout import (
        unified_kv_layout_enabled_for_architecture,
    )

    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"Inkling on TPU runs in bfloat16, got {model_config.dtype}; serve "
            "with --dtype bfloat16."
        )
    if model_config.enable_prompt_embeds:
        # The model RMS-normalizes the token embeddings; a prompt embedding
        # cannot be told apart from an already-normalized one.
        raise NotImplementedError(
            "Inkling on TPU does not support prompt embeddings; run without "
            "--enable-prompt-embeds."
        )
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            "Inkling on TPU does not support speculative decoding (MTP) yet; "
            "run without --speculative-config."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "Inkling on TPU does not support LoRA; run without --enable-lora."
        )
    kv_transfer = vllm_config.kv_transfer_config
    if kv_transfer is not None and kv_transfer.kv_connector != "DecodeBenchConnector":
        raise NotImplementedError(
            "Inkling on TPU supports no KV connector except DecodeBenchConnector "
            f"(got {kv_transfer.kv_connector}); remove --kv-transfer-config."
        )
    if unified_kv_layout_enabled_for_architecture(model_config.architecture):
        raise NotImplementedError(
            "Inkling on TPU keeps its conv states in per-layer slots, not the "
            "unified KV pool; unset TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL."
        )
    # The plugin refuses this too, but only at KV-cache initialization.
    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        raise NotImplementedError(
            "Inkling on TPU does not support VLLM_TPU_BLOCK_MAJOR_KV=1 with its "
            "mix of sliding-window and full-attention KV caches; unset "
            "VLLM_TPU_BLOCK_MAJOR_KV."
        )


def _check_parallelism(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Inkling on TPU does not support pipeline parallelism; run with "
            "--pipeline-parallel-size 1."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            "Inkling on TPU does not support context parallelism; run with "
            "--prefill-context-parallel-size 1 and "
            "--decode-context-parallel-size 1."
        )
    if parallel_config.enable_eplb:
        raise NotImplementedError(
            "Inkling on TPU has not been validated with EPLB; run without "
            "--enable-eplb."
        )
    text_config = vllm_config.model_config.hf_text_config
    tp_size = parallel_config.tensor_parallel_size
    kinds = {
        "sliding": (
            text_config.swa_num_attention_heads,
            text_config.swa_num_key_value_heads,
            text_config.swa_head_dim,
        ),
        "global": (
            text_config.num_attention_heads,
            text_config.num_key_value_heads,
            text_config.head_dim,
        ),
    }
    for kind, (num_heads, num_kv_heads, _) in kinds.items():
        # Every rank holds whole KV heads, or one KV head replicated over
        # tp_size / num_kv_heads ranks whose query heads all map onto it.
        kv_layout_ok = num_kv_heads % tp_size == 0 or tp_size % num_kv_heads == 0
        if num_heads % tp_size or not kv_layout_ok:
            raise NotImplementedError(
                f"Inkling on TPU needs tensor_parallel_size to divide the "
                f"{num_heads} {kind} query heads and to divide or be a multiple "
                f"of their {num_kv_heads} KV heads, got {tp_size}."
            )
    # Both layer kinds share one KV page size: the kind with fewer KV heads per
    # rank repeats them up to the other's count (cache_kv_heads).
    heads = {(local_kv_heads(kv, tp_size), dim) for _, kv, dim in kinds.values()}
    counts = sorted(count for count, _ in heads)
    if len({dim for _, dim in heads}) > 1 or counts[-1] % counts[0]:
        raise NotImplementedError(
            "Inkling on TPU needs one head_dim and KV heads per rank that divide "
            f"each other on sliding and global layers, got (heads, head_dim) "
            f"{sorted(heads)} at tensor_parallel_size {tp_size}."
        )


def cache_kv_heads(text_config, tp_size: int) -> int:
    """KV heads per rank in every layer's KV cache: the larger of the sliding
    and global layers' counts."""
    return max(
        local_kv_heads(text_config.swa_num_key_value_heads, tp_size),
        local_kv_heads(text_config.num_key_value_heads, tp_size),
    )

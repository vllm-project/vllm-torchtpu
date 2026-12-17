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
"""Config checks for the TPU Inkling2 loop text model (Inkling-2-Mini).

Imported by ``register()``, so it imports neither torch nor transformers at
module level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# The quant config's registered name (quant.TPUInkling2LoopQuantConfig, which
# imports JAX); distinct from the sibling non-loop model's "inkling2".
INKLING2_LOOP_QUANT_METHOD = "inkling2_loop"
# The quant_method of the checkpoint's hf_quant_config.json.
CHECKPOINT_QUANT_FORMAT = "inkling2"
# What vLLM resolves the checkpoint's config.json quantization_config to.
_STUB_QUANT_METHOD = "modelopt_fp4"


class TPUInkling2LoopConfig(VerifyAndUpdateConfig):
    """Rejects or turns off what the TPU Inkling2 loop model does not support."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        _check_features(vllm_config)
        _check_parallelism(vllm_config)
        _load_quant_config(vllm_config)
        _default_vocab_parallel_sampling(vllm_config)
        cache_config = vllm_config.cache_config
        # The conv states live in per-layer runner slots (conv_state.Inkling2ConvState),
        # which a prefix-cache hit cannot restore.
        if cache_config.enable_prefix_caching:
            logger.warning(
                "Inkling2 on TPU does not support prefix caching; turning it "
                "off. Pass --no-enable-prefix-caching to silence this."
            )
            cache_config.enable_prefix_caching = False
        # Windows are set per layer (None on the global layers); Attention
        # falls back to `cache_config.sliding_window` and would window them.
        cache_config.sliding_window = None


def _default_vocab_parallel_sampling(vllm_config: VllmConfig) -> None:
    """Samples from each rank's LM-head shard unless the launch picks a mode:
    only per-row (value, id) pairs cross TP, not the fp32 [rows, vocab]
    logits (runner/distributed_sampling.py)."""
    # Imports torch.
    from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

    additional_config = vllm_config.additional_config
    if VOCAB_PARALLEL_SAMPLING_KEY not in additional_config:
        additional_config[VOCAB_PARALLEL_SAMPLING_KEY] = "all"
        logger.info(
            "Inkling2 on TPU: additional_config[%r] defaults to 'all'; set it to "
            "'off' to sample from the gathered full logits.",
            VOCAB_PARALLEL_SAMPLING_KEY,
        )


def _load_quant_config(vllm_config: VllmConfig) -> None:
    """Puts the checkpoint's hf_quant_config.json in place of the ModelOpt
    stub its config.json declares, for TPUInkling2LoopQuantConfig.from_config.

    Runs here, in the process that builds the config, because the workers
    get the config but may not see the checkpoint directory.
    """
    model_config = vllm_config.model_config
    # vLLM probes the TPU ModelOpt NVFP4 config (tpu-modelopt_fp4) before the
    # model-registered inkling2_loop one, so the ModelOpt stub in config.json
    # may resolve to modelopt_fp4.
    if model_config.quantization == _STUB_QUANT_METHOD:
        model_config.quantization = INKLING2_LOOP_QUANT_METHOD
    if model_config.quantization != INKLING2_LOOP_QUANT_METHOD:
        raise NotImplementedError(
            f"Inkling2 loop models on TPU serve the checkpoint's "
            f"{CHECKPOINT_QUANT_FORMAT!r} format, got "
            f"quantization={model_config.quantization!r}; run without --quantization."
        )
    hf_config = model_config.hf_config
    quant_config = getattr(hf_config, "quantization_config", None) or {}
    if quant_config.get("quant_method") == CHECKPOINT_QUANT_FORMAT:
        return
    # Imports torch.
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    file_name = "hf_quant_config.json"
    loaded = get_hf_file_to_dict(file_name, model_config.model, model_config.revision)
    if loaded is None or loaded.get("quant_method") != CHECKPOINT_QUANT_FORMAT:
        raise ValueError(
            f"Inkling2 checkpoints keep their per-tensor precisions in {file_name} "
            f"with quant_method {CHECKPOINT_QUANT_FORMAT!r}; {model_config.model} "
            "has none."
        )
    hf_config.quantization_config = loaded


def _check_features(vllm_config: VllmConfig) -> None:
    # register() imports this module and must not import torch.
    import torch

    from vllm_torchtpu.gdn_pool_layout import (
        unified_kv_layout_enabled_for_architecture,
    )

    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"Inkling2 on TPU runs in bfloat16, got {model_config.dtype}; serve "
            "with --dtype bfloat16."
        )
    if model_config.enable_prompt_embeds:
        # The model RMS-normalizes the token embeddings; a prompt embedding
        # cannot be told apart from an already-normalized one.
        raise NotImplementedError(
            "Inkling2 on TPU does not support prompt embeddings; run without "
            "--enable-prompt-embeds."
        )
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            "Inkling2 on TPU does not support speculative decoding yet; run "
            "without --speculative-config."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "Inkling2 on TPU does not support LoRA; run without --enable-lora."
        )
    kv_transfer = vllm_config.kv_transfer_config
    if kv_transfer is not None and kv_transfer.kv_connector != "DecodeBenchConnector":
        raise NotImplementedError(
            "Inkling2 on TPU supports no KV connector except DecodeBenchConnector "
            f"(got {kv_transfer.kv_connector}); remove --kv-transfer-config."
        )
    if unified_kv_layout_enabled_for_architecture(model_config.architecture):
        raise NotImplementedError(
            "Inkling2 on TPU keeps its conv states in per-layer slots, not the "
            "unified KV pool; unset TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL."
        )
    # The plugin refuses this too, but only at KV-cache initialization.
    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        raise NotImplementedError(
            "Inkling2 on TPU does not support VLLM_TPU_BLOCK_MAJOR_KV=1 with its "
            "mix of sliding-window and full-attention KV caches; unset "
            "VLLM_TPU_BLOCK_MAJOR_KV."
        )


def _check_parallelism(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Inkling2 on TPU does not support pipeline parallelism; run with "
            "--pipeline-parallel-size 1."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            "Inkling2 on TPU does not support context parallelism; run with "
            "--prefill-context-parallel-size 1 and "
            "--decode-context-parallel-size 1."
        )
    if parallel_config.enable_eplb:
        raise NotImplementedError(
            "Inkling2 on TPU has not been validated with EPLB; run without "
            "--enable-eplb."
        )
    text_config = vllm_config.model_config.hf_text_config
    tp_size = parallel_config.tensor_parallel_size
    num_heads = text_config.num_attention_heads
    num_kv_heads = text_config.num_key_value_heads
    # Every rank holds whole KV heads, or one KV head replicated over
    # tp_size / num_kv_heads ranks whose query heads all map onto it.
    kv_layout_ok = num_kv_heads % tp_size == 0 or tp_size % num_kv_heads == 0
    if num_heads % tp_size or not kv_layout_ok:
        valid = [
            n
            for n in range(1, num_heads + 1)
            if num_heads % n == 0 and (num_kv_heads % n == 0 or n % num_kv_heads == 0)
        ]
        raise NotImplementedError(
            f"Inkling2 on TPU needs tensor_parallel_size to divide the "
            f"{num_heads} query heads and to divide or be a multiple of the "
            f"{num_kv_heads} KV heads: use one of {valid}, got {tp_size}."
        )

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
"""Config checks for the TPU Ergo model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# MXFP8 block size along the contracting dimension.
_MXFP8_BLOCK = 32


class TPUErgoConfig(VerifyAndUpdateConfig):
    """Rejects the configurations the TPU Ergo model does not support, before
    the weights load."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        _check_features(vllm_config)
        _check_parallelism(vllm_config)
        _check_checkpoint(vllm_config)


def _check_features(vllm_config: VllmConfig) -> None:
    # register() imports this module and must not import torch.
    import torch

    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"Ergo on TPU runs in bfloat16, got {model_config.dtype}; serve with "
            "--dtype bfloat16."
        )
    if model_config.quantization != "mxfp8":
        raise NotImplementedError(
            "Ergo on TPU serves the MXFP8 checkpoint (quant_method 'mxfp8'), got "
            f"quantization={model_config.quantization!r}."
        )
    if vllm_config.speculative_config is not None:
        raise NotImplementedError(
            "Ergo on TPU does not support speculative decoding; run without "
            "--speculative-config."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "Ergo on TPU does not support LoRA; run without --enable-lora."
        )
    # The plugin refuses this too, but only after the weights load.
    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        raise NotImplementedError(
            "Ergo on TPU does not support VLLM_TPU_BLOCK_MAJOR_KV=1 with its mix of "
            "sliding-window and full-attention KV caches; unset "
            "VLLM_TPU_BLOCK_MAJOR_KV."
        )


def _check_parallelism(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    hf_config = vllm_config.model_config.hf_config
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Ergo on TPU does not support pipeline parallelism; run with "
            "--pipeline-parallel-size 1."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            "Ergo on TPU does not support context parallelism; run with "
            "--prefill-context-parallel-size 1 and --decode-context-parallel-size 1."
        )
    if parallel_config.data_parallel_size > 1:
        raise NotImplementedError(
            "Ergo on TPU does not support data parallelism; run with "
            "--data-parallel-size 1."
        )
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise NotImplementedError(
            "Ergo on TPU does not support sequence-parallel MoE; unset "
            "TPU_MOE_SEQUENCE_PARALLEL."
        )
    if parallel_config.enable_eplb:
        raise NotImplementedError(
            "Ergo on TPU does not support EPLB; run without --enable-eplb."
        )
    tp_size = parallel_config.tensor_parallel_size
    if parallel_config.enable_expert_parallel:
        if parallel_config.expert_placement_strategy != "linear":
            raise NotImplementedError(
                "Ergo on TPU needs linear expert placement, got "
                f"{parallel_config.expert_placement_strategy!r}."
            )
        if hf_config.num_experts % tp_size:
            raise NotImplementedError(
                f"Ergo on TPU needs the expert-parallel size ({tp_size}) to divide "
                f"num_experts ({hf_config.num_experts})."
            )
    elif tp_size > 1:
        # Each route is normalized whole, so TP-sharded experts would need
        # their partial rows reduced before the norm; not implemented.
        raise NotImplementedError(
            "Ergo on TPU with --tensor-parallel-size > 1 needs "
            "--enable-expert-parallel."
        )
    num_kv_heads = hf_config.num_key_value_heads
    # QKVParallelLinear shards the KV heads, or replicates them when TP is a
    # multiple of their count.
    kv_shardable = (
        tp_size % num_kv_heads == 0
        if tp_size >= num_kv_heads
        else num_kv_heads % tp_size == 0
    )
    if hf_config.num_attention_heads % tp_size or not kv_shardable:
        raise NotImplementedError(
            f"Ergo on TPU cannot shard {hf_config.num_attention_heads} query and "
            f"{num_kv_heads} KV heads over TP={tp_size}."
        )


def _check_checkpoint(vllm_config: VllmConfig) -> None:
    hf_config = vllm_config.model_config.hf_config
    if not hf_config.num_experts:
        raise NotImplementedError("Dense Ergo models are not supported.")
    if not hf_config.moe_expert_output_rms_norm:
        raise NotImplementedError("Ergo requires moe_expert_output_rms_norm=true.")
    routing = getattr(hf_config, "moe_routing_method", "sigmoid_topk")
    if routing != "sigmoid_topk":
        raise NotImplementedError(
            f"Ergo on TPU supports moe_routing_method='sigmoid_topk', got {routing!r}."
        )
    if getattr(hf_config, "moe_latent_size", 0):
        raise NotImplementedError("Ergo on TPU does not support latent MoE.")
    if hf_config.tie_word_embeddings:
        raise NotImplementedError("Ergo on TPU requires untied embeddings.")
    for name in ("hidden_size", "moe_intermediate_size"):
        if getattr(hf_config, name) % _MXFP8_BLOCK:
            raise NotImplementedError(
                f"Ergo MXFP8 experts need {name} divisible by {_MXFP8_BLOCK}."
            )

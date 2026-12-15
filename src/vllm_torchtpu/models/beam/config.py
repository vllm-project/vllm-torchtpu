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
"""Config checks for the TPU Beam text model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs
from vllm_torchtpu.spec_decode import dflash2_architectures

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig


class TPUBeamConfig(VerifyAndUpdateConfig):
    """Rejects the configurations the TPU Beam model does not support.

    Upstream Beam has no config hook; it rejects EPLB, sequence-parallel MoE
    and tied embeddings in BeamForCausalLM.__init__, and clears
    ``cache_config.sliding_window`` in BeamModel.__init__. Both run here, so the
    checks fail before the weights load and the model leaves the config alone.

    Sequence-parallel MoE is not the same switch on TPU: upstream turns it on
    for any DP + EP layout with TP > 1, so it rejects those layouts. TPU runs
    them on its regular MoE path and turns sequence-parallel MoE on only with
    TPU_MOE_SEQUENCE_PARALLEL, which is what this hook rejects.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        _check_features(vllm_config)
        _check_parallelism(vllm_config)
        _check_speculative(vllm_config)
        _check_checkpoint(vllm_config)
        # Beam sets the window per layer from `layer_types` (None on the
        # full-attention layers); Attention.__init__ falls back to
        # `cache_config.sliding_window` for those and would give them a window.
        vllm_config.cache_config.sliding_window = None


def _check_features(vllm_config: VllmConfig) -> None:
    """Rejects engine features and TPU flags the model does not support."""
    # register() imports this module and must not import torch.
    import torch

    dtype = vllm_config.model_config.dtype
    if dtype != torch.bfloat16:
        # The TPU GateLinear's fp32-accurate router needs bf16 activations.
        raise NotImplementedError(
            f"Beam on TPU runs in bfloat16, got {dtype}; serve with --dtype bfloat16."
        )
    if vllm_config.lora_config is not None:
        raise NotImplementedError(
            "Beam on TPU does not support LoRA; run without --enable-lora."
        )
    # The plugin refuses this too, but only at KV-cache initialization after
    # the weights load, and not at all with --disable-hybrid-kv-cache-manager.
    if envs.VLLM_TPU_BLOCK_MAJOR_KV:
        raise NotImplementedError(
            "Beam on TPU does not support VLLM_TPU_BLOCK_MAJOR_KV=1 with its "
            "mix of sliding-window and full-attention KV caches; unset "
            "VLLM_TPU_BLOCK_MAJOR_KV."
        )
    # The runner refuses this too, but only after the weights load.
    if envs.TPU_GREEDY_TOP_TOKENS:
        raise NotImplementedError(
            "Beam on TPU does not support TPU_GREEDY_TOP_TOKENS=1: the runner "
            "refuses models with a TPU-specific compute_logits; unset "
            "TPU_GREEDY_TOP_TOKENS."
        )


def _check_speculative(vllm_config: VllmConfig) -> None:
    """Admits only the Beam DFlash2 drafter, in the modes TPU implements."""
    spec = vllm_config.speculative_config
    if spec is None:
        return
    draft_config = spec.draft_model_config
    raw_archs = draft_config.architectures if draft_config is not None else None
    if (
        spec.method != "dflash"
        or not raw_archs
        or len(raw_archs) != 1
        or dflash2_architectures.SERVED_DFLASH2_DRAFT_TARGET_ARCHITECTURES.get(
            raw_archs[0]
        )
        != "BeamForCausalLM"
    ):
        raise NotImplementedError(
            "Beam on TPU supports only the DFlash2 drafter "
            "reflection/Beam-1.0-501B-A23B-DFlash2 (method 'dflash'), got method "
            f"{spec.method!r} with draft architectures "
            f"{raw_archs}; use that drafter or run without "
            "--speculative-config."
        )
    assert draft_config is not None
    num_target_layers = vllm_config.model_config.hf_config.num_hidden_layers
    dflash_cfg = getattr(draft_config.hf_config, "dflash_config", None)
    if not isinstance(dflash_cfg, dict) or not dflash_cfg.get("target_layer_ids"):
        raise ValueError(
            "The DFlash2 drafter config must define a non-empty "
            f"dflash_config['target_layer_ids'], got {dflash_cfg!r}; "
            "use the released drafter checkpoint "
            "reflection/Beam-1.0-501B-A23B-DFlash2."
        )
    block_size = dflash_cfg.get("block_size")
    if not isinstance(block_size, int) or block_size < 2:
        raise ValueError(
            "The DFlash2 drafter config must define integer "
            f"dflash_config['block_size'] >= 2, got {block_size!r}; "
            "use the released drafter checkpoint "
            "reflection/Beam-1.0-501B-A23B-DFlash2."
        )
    max_drafts = block_size - 1
    if spec.num_speculative_tokens > max_drafts:
        raise NotImplementedError(
            f"The Beam DFlash2 drafter drafts at most {max_drafts} tokens "
            f"(dflash_config['block_size']={block_size}), got "
            f"num_speculative_tokens={spec.num_speculative_tokens}; "
            f"use {max_drafts} or fewer."
        )
    target_layer_ids = dflash_cfg["target_layer_ids"]
    invalid = [i for i in target_layer_ids if not 0 <= i < num_target_layers]
    if invalid:
        raise ValueError(
            f"The DFlash2 drafter reads target layers {invalid}, outside the "
            f"target's {num_target_layers} layers; use a drafter trained for "
            "this target."
        )
    # A drafter whose TP differs from the target (such as draft_tp=1 with a
    # sharded target, which gets a host-gathered lm_head copy) is unvalidated.
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    if spec.draft_tensor_parallel_size not in (None, tp_size):
        raise NotImplementedError(
            "Beam DFlash2 on TPU requires draft_tensor_parallel_size to match "
            f"tensor_parallel_size={tp_size}, got "
            f"{spec.draft_tensor_parallel_size!r}; leave "
            f"draft_tensor_parallel_size unset or set it to {tp_size}."
        )
    _check_drafter(draft_config.hf_config, tp_size)


def _check_drafter(draft_hf_config: PretrainedConfig, tp_size: int) -> None:
    """Rejects drafter checkpoints or TP layouts ``DFlash2BeamForCausalLM`` lacks."""
    # TP shards whole KV heads (upstream's KV-head replication for TP above the
    # KV head count is not ported); Q heads are a multiple of KV heads.
    total_num_kv_heads = draft_hf_config.num_key_value_heads
    total_num_heads = draft_hf_config.num_attention_heads
    if total_num_kv_heads % tp_size != 0 or total_num_heads % tp_size != 0:
        valid_tp_sizes = [
            n
            for n in range(1, total_num_kv_heads + 1)
            if total_num_kv_heads % n == 0 and total_num_heads % n == 0
        ]
        raise NotImplementedError(
            "DFlash2 Beam drafter on TPU requires tensor_parallel_size to divide "
            f"num_key_value_heads ({total_num_kv_heads}) and num_attention_heads "
            f"({total_num_heads}): use tensor_parallel_size in {valid_tp_sizes}, "
            f"got {tp_size}."
        )
    is_causal = getattr(draft_hf_config, "is_causal", True)
    if is_causal is not False:
        raise ValueError(
            "DFlash2 drafter attention must be non-causal, got "
            f'is_causal={is_causal!r}; set "is_causal": false in the '
            "drafter's config.json."
        )
    layer_types = getattr(draft_hf_config, "layer_types", None)
    if not layer_types:
        raise ValueError(
            "The Beam DFlash2 drafter config must specify non-empty layer_types "
            f"of 'sliding_attention', got {layer_types!r}; use a drafter whose "
            'layer_types are all "sliding_attention".'
        )
    for layer_idx, layer_type in enumerate(layer_types):
        if layer_type != "sliding_attention":
            raise ValueError(
                f"DFlash2 drafter layer {layer_idx} must be "
                f"'sliding_attention', got {layer_type!r}; use a drafter whose "
                'layer_types are all "sliding_attention".'
            )
    # Qwen3Config drops sliding_window unless use_sliding_window is set,
    # which would silently turn every draft layer into full attention.
    if draft_hf_config.sliding_window is None:
        raise ValueError(
            "The Beam DFlash2 drafter's layers are sliding-window, but its "
            "config resolves sliding_window to None; set "
            '"use_sliding_window": true in the drafter\'s config.json.'
        )
    rope_type = (draft_hf_config.rope_parameters or {}).get("rope_type", "default")
    if rope_type != "default":
        raise NotImplementedError(
            "DFlash2 Beam drafter on TPU supports only default RoPE, got "
            f"rope_type={rope_type!r}; sizing the cache to max_model_len is "
            "exact only for unscaled RoPE."
        )


def _check_parallelism(vllm_config: VllmConfig) -> None:
    """Rejects parallel layouts the model does not support."""
    parallel_config = vllm_config.parallel_config
    hf_config = vllm_config.model_config.hf_config
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Beam on TPU does not support pipeline parallelism; run with "
            "--pipeline-parallel-size 1."
        )
    if (
        parallel_config.prefill_context_parallel_size > 1
        or parallel_config.decode_context_parallel_size > 1
    ):
        raise NotImplementedError(
            "Beam on TPU does not support context parallelism yet; run with "
            "--prefill-context-parallel-size 1 and "
            "--decode-context-parallel-size 1."
        )
    # Checks the flag, not use_sequence_parallel_moe: on a first config build
    # this hook runs before the platform patches that property, so it may
    # still be upstream's (EP, TP > 1, DP > 1). The flag is TPU's only switch
    # for it, so it is rejected whatever the layout.
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise NotImplementedError(
            "Beam on TPU has not been validated with sequence-parallel MoE; "
            "unset TPU_MOE_SEQUENCE_PARALLEL."
        )
    if parallel_config.enable_eplb:
        # Expert parallelism is validated; expert rebalancing is not.
        raise NotImplementedError(
            "Beam on TPU has not been validated with EPLB; run without --enable-eplb."
        )
    # The merged QKV + output-gate projection shards whole KV heads (upstream's
    # separate projections for TP above the KV head count are not ported).
    # The query heads are a multiple of the KV heads, so they divide too.
    tp_size = parallel_config.tensor_parallel_size
    num_kv_heads = hf_config.num_key_value_heads
    if num_kv_heads % tp_size != 0:
        valid_tp_sizes = [
            n for n in range(1, num_kv_heads + 1) if num_kv_heads % n == 0
        ]
        raise NotImplementedError(
            "Beam on TPU requires tensor_parallel_size to divide "
            f"num_key_value_heads ({num_kv_heads}): use one of {valid_tp_sizes}, "
            f"got {tp_size}."
        )


def _check_checkpoint(vllm_config: VllmConfig) -> None:
    """Rejects checkpoint configs the model does not implement."""
    hf_config = vllm_config.model_config.hf_config
    if hf_config.hidden_act != "silu":
        raise NotImplementedError(
            "Beam on TPU supports only hidden_act='silu', got "
            f"{hf_config.hidden_act!r}; use a checkpoint with SiLU MLPs."
        )
    rope_type = (hf_config.rope_parameters or {}).get("rope_type", "default")
    if rope_type != "default":
        # BeamAttention sizes get_rope to max_model_len, which is exact only
        # for unscaled ("default") RoPE.
        raise NotImplementedError(
            "Beam on TPU supports only rope_type='default', got "
            f"{rope_type!r}; use a checkpoint with unscaled RoPE."
        )
    if hf_config.tie_word_embeddings:
        raise NotImplementedError(
            "Beam on TPU requires tie_word_embeddings=False; use a checkpoint "
            "with a separate lm_head."
        )

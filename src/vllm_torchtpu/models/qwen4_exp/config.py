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
"""Config checks for the TPU Qwen4Exp text model.

Also serves Qwen4-MoE checkpoints (``model_type: qwen4_moe``), which have the
Qwen4Exp layer structure, config fields and weight names under new names.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar, cast

import transformers.configuration_utils as _hf_config_utils
import vllm.envs as vllm_envs
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from vllm.model_executor.models.config import Qwen4ExpForCausalLMConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY

from vllm_torchtpu import envs
from vllm_torchtpu.additional_config_flags import (
    ATTN_BATCHED_RPA_KEY,
    additional_config_bool,
)
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.gdn_pool_layout import unified_kv_layout_enabled_for_architecture
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from transformers.configuration_utils import SubConfigSpec
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig


def _verify_with_parallel_config(
    model_config: ModelConfig, parallel_config: ParallelConfig
) -> None:
    # vLLM documents --enable-hc-sp as ignored at TP=1.
    if parallel_config.tensor_parallel_size == 1 and parallel_config.enable_hc_sp:
        init_logger(__name__).info_once(
            "Disabling --enable-hc-sp for Qwen4Exp because tensor_parallel_size=1."
        )
        parallel_config.enable_hc_sp = False
    enable_hc_sp = parallel_config.enable_hc_sp
    parallel_config.enable_hc_sp = False
    type(model_config).verify_with_parallel_config(model_config, parallel_config)
    parallel_config.enable_hc_sp = enable_hc_sp


def _verify_parallel_config(parallel_config: ParallelConfig) -> None:
    """Rejects parallelism modes not yet supported by Qwen4Exp on TPU."""
    if parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError("Qwen4Exp on TPU requires pipeline_parallel_size=1.")
    if parallel_config.data_parallel_size > 1:
        raise NotImplementedError(
            "Qwen4Exp on TPU does not support data parallelism yet."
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


# Architectures a Qwen4-MoE checkpoint can declare; both serve the Qwen4Exp
# text model.
QWEN4_MOE_ARCHITECTURES = (
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
)


# TODO: drop these subclasses and register_qwen4_moe_hf_config() once the
# pinned transformers or vLLM parses qwen4_moe configs itself.
# These subclasses parse Qwen4-MoE checkpoints with the Qwen4Exp fields, which
# keeps transformers' relabeling of full_attention layers to indexed_attention.
# They are separate classes because vLLM's config registry sets model_type on
# the class it registers.
class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    """Qwen4Exp text config under the Qwen4-MoE model type."""

    model_type = "qwen4_moe_text"


class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    """Qwen4Exp vision config under the Qwen4-MoE model type."""

    model_type = "qwen4_moe_vision"


def _sub_config_spec(config_class: type) -> SubConfigSpec:
    # SubConfigSpec was added in transformers 5.20.0; older versions wrap bare
    # config classes on subclass creation.
    spec_cls = _hf_config_utils.__dict__.get("SubConfigSpec")
    if spec_cls is None:
        return cast("SubConfigSpec", config_class)
    return spec_cls(config_class=config_class)


class Qwen4MoeConfig(Qwen4ExpConfig):
    """Qwen4Exp config under the Qwen4-MoE model type."""

    model_type = "qwen4_moe"
    sub_configs_defaults: ClassVar[dict[str, SubConfigSpec]] = {
        "vision_config": _sub_config_spec(Qwen4MoeVisionConfig),
        "text_config": _sub_config_spec(Qwen4MoeTextConfig),
    }


def register_qwen4_moe_hf_config() -> None:
    """Let vLLM parse Qwen4-MoE checkpoints, which transformers cannot yet.

    Registers the multimodal (``qwen4_moe``) and text-only (``qwen4_moe_text``)
    model types. A model type vLLM already registers keeps vLLM's config.
    """
    for config_class in (Qwen4MoeConfig, Qwen4MoeTextConfig):
        if config_class.model_type not in _CONFIG_REGISTRY:
            _CONFIG_REGISTRY[config_class.model_type] = config_class


class TPUQwen4ExpConfig(Qwen4ExpForCausalLMConfig):
    """Upstream Qwen4Exp checks, plus the features the TPU model lacks yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen4ExpForCausalLMConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        text_config = model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        # vLLM admits --enable-hc-sp only on CUDA and ROCm. Therefore, we
        # create a hook that ensures enable_hc_sp is correctly respected.
        model_config.verify_with_parallel_config = functools.partial(
            _verify_with_parallel_config, model_config
        )
        # Each PLE layer keeps its state in a unified-pool block of its GDN
        # layer's spec (see Qwen4ExpPLELayer; transformers admits PLE only on
        # linear_attention layers).
        has_ple = bool(text_config.ple_layer_ids)
        has_sparse_qsa = (
            text_config.indexer_budget is not None
            and model_config.max_model_len > text_config.indexer_budget
            and "indexed_attention" in (text_config.layer_types or ())
        )
        if has_ple and not unified_kv_layout_enabled_for_architecture(
            model_config.architecture
        ):
            raise NotImplementedError(
                "Qwen4Exp n-gram PLE keeps its state in the unified KV pool; "
                "unset TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
            )
        if (has_ple or has_sparse_qsa) and unified_block_major_enabled(vllm_config):
            raise NotImplementedError(
                "Qwen4Exp PLE/QSA does not support block-major unified KV pools; "
                "unset VLLM_TPU_BLOCK_MAJOR_KV."
            )
        # Sparse QSA has no attention plan on LBHNC pages, which the platform
        # may pick for FP8 pages that pad. Left open under
        # VLLM_TPU_BLOCK_MAJOR_KV, whose FLASH_ATTN layout is BLNHC and under
        # which the platform never prefers LBHNC.
        if (
            has_sparse_qsa
            and vllm_config.cache_config.kv_cache_layout is None
            and vllm_envs.VLLM_KV_CACHE_LAYOUT is None
            and not envs.VLLM_TPU_BLOCK_MAJOR_KV
        ):
            vllm_config.cache_config.kv_cache_layout = "LBNHC"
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
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Qwen4Exp on TPU does not support speculative decoding yet."
            )
        # Also checked at TpuPlatform startup; kept for direct model-config callers.
        additional_config_bool(vllm_config, ATTN_BATCHED_RPA_KEY)
        _verify_parallel_config(parallel_config)

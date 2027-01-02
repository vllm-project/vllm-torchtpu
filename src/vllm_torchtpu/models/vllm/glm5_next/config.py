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
"""Config checks for the TPU GLM-5.3-Flash model.

Kept free of the model implementation so registering it in
`MODELS_CONFIG_MAP` costs one small import.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from vllm.model_executor.models.config import Glm5NextModelConfig

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

logger = init_logger(__name__)

MLA_IMPL_AUTO = "auto"
MLA_IMPL_ABSORBED = "absorbed"
MLA_IMPL_DSA = "dsa"
_VALID_MLA_IMPLS = (MLA_IMPL_ABSORBED, MLA_IMPL_DSA)
_FP8_CACHE_DTYPES = ("fp8", "fp8_e4m3")

# Width of the all-zero rope slot the absorbed MLA path appends to the latent.
# The dense MLA kernel needs a non-empty rope part; zeros contribute nothing
# to the scores, so attention stays NoPE. The "dsa" path runs the NoPE-only
# sparse MLA kernel and has no rope slot.
GLM53_MLA_ROPE_PAD = 64


def glm53_mla_impl(text_config: Any | None = None) -> str:
    """The resolved MLA implementation: `"dsa"` or `"absorbed"`.

    `"auto"` (the default of `VLLM_TPU_GLM53_MLA_IMPL`) selects `"dsa"` when
    `text_config` defines `index_topk` and `"absorbed"` otherwise. `"absorbed"`
    caches the latent (plus the zero rope slot) and runs the absorbed MLA
    kernel; `"dsa"` caches the latent alone (no rope slot) in the sparse MLA
    layout, runs the checkpoint's kpool indexer and attends to the selected
    tokens only.
    """
    raw = (envs.VLLM_TPU_GLM53_MLA_IMPL or MLA_IMPL_AUTO).strip().lower()
    if raw != MLA_IMPL_AUTO:
        if raw not in _VALID_MLA_IMPLS:
            raise ValueError(
                f"Unsupported VLLM_TPU_GLM53_MLA_IMPL={raw!r}; expected one of "
                f"('auto', 'dsa', 'absorbed')."
            )
        return raw
    if text_config is not None and getattr(text_config, "index_topk", None) is not None:
        return MLA_IMPL_DSA
    return MLA_IMPL_ABSORBED


def glm53_mla_rope_dim(impl: str | None = None, text_config: Any | None = None) -> int:
    """The latent MLA's (zero) rope width: the pad for `"absorbed"`, 0 for `"dsa"`."""
    resolved = impl or glm53_mla_impl(text_config)
    return 0 if resolved == MLA_IMPL_DSA else GLM53_MLA_ROPE_PAD


def glm53_latent_mla(impl: str | None = None, text_config: Any | None = None) -> bool:
    """Whether the MLA layers cache the latent (`"absorbed"` or `"dsa"`)."""
    resolved = impl or glm53_mla_impl(text_config)
    return resolved in (MLA_IMPL_ABSORBED, MLA_IMPL_DSA)


def apply_host_dispatch_defaults(vllm_config: VllmConfig) -> None:
    """Turn on the host-side dispatch options of ``compile_options`` (the lean
    model forward and direct calls of single-partition programs) unless the
    user set them: at one concurrent request the decode step's serial host
    loop, not the device, sets the step period."""
    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        return
    section = additional.setdefault(compile_options.SECTION, {})
    # Any other type is the user's, and compile_options.get rejects it.
    if isinstance(section, dict):
        section.setdefault("lean_aot_forward", True)
        section.setdefault("direct_split_call", True)


def apply_cpu_pinning_defaults(vllm_config: VllmConfig) -> None:
    """Pin each worker's serving thread to a core of its own (``cpu_pinning``)
    unless the user set the keys."""
    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        return
    # Every TP worker's host loop sits on the decode step's dispatch chain, and
    # each step waits for the slowest of the eight. Unpinned, a worker's
    # serving thread moved between a fast and a ~25% slower placement (far
    # NUMA node or a busy SMT sibling) for seconds at a time; a whole core of
    # its own on its chip's node keeps it on the fast one.
    additional.setdefault(cpu_pinning.KEY, True)
    additional.setdefault(cpu_pinning.SERVING_CORE_KEY, True)


class TPUGlm5NextConfig(Glm5NextModelConfig):
    """Upstream GLM-5.3-Flash checks, plus what the TPU model needs."""

    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        """Describes the TPU attention layout to vLLM.

        The `"dsa"` path caches the 512-channel NoPE latent alone
        (`qk_rope_head_dim=0`), while the `"absorbed"` path appends a zero rope
        slot of `GLM53_MLA_ROPE_PAD` channels for the dense MLA kernel.
        The KV cache spec, attention backend choice and hybrid page sizing all
        read this, so it must match the attention layers the model builds.
        """
        Glm5NextModelConfig.verify_and_update_model_config(model_config)
        text_config = model_config.hf_text_config
        arch = model_config.model_arch_config
        impl = glm53_mla_impl(text_config)
        model_config.model_arch_config = dataclasses.replace(
            arch,
            is_deepseek_mla=True,
            head_size=int(text_config.kv_lora_rank) + glm53_mla_rope_dim(impl),
        )

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Glm5NextModelConfig.verify_and_update_config(vllm_config)
        apply_host_dispatch_defaults(vllm_config)
        apply_cpu_pinning_defaults(vllm_config)
        model_config = vllm_config.model_config
        text_config = model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        if int(text_config.qk_rope_head_dim or 0) != 0:
            raise NotImplementedError(
                "GLM-5.3-Flash on TPU supports NoPE MLA only "
                f"(qk_rope_head_dim=0), got {text_config.qk_rope_head_dim}."
            )
        if not getattr(text_config, "mhc", True):
            raise NotImplementedError(
                "GLM-5.3-Flash on TPU requires the hyper-connection (mhc=True) variant."
            )
        for name in ("num_attention_heads", "linear_num_heads"):
            heads = int(getattr(text_config, name))
            if heads % tp_size:
                raise ValueError(
                    f"GLM-5.3-Flash {name}={heads} is not divisible by "
                    f"tensor_parallel_size={tp_size}."
                )
        if getattr(vllm_config.parallel_config, "enable_eplb", False):
            raise NotImplementedError(
                "GLM-5.3-Flash on TPU does not yet support dynamic EPLB "
                "(--enable-eplb)."
            )
        kv_transfer_cfg = getattr(vllm_config, "kv_transfer_config", None)
        if kv_transfer_cfg is not None:
            from vllm_torchtpu import _OFFLOADING_CONNECTORS, gdn_pool_layout
            from vllm_torchtpu.distributed.kv_transfer.connector_names import (
                kv_connector_names,
            )

            arch = getattr(model_config, "architecture", "")
            names = kv_connector_names(kv_transfer_cfg) or (
                (kv_transfer_cfg.kv_connector,)
                if getattr(kv_transfer_cfg, "kv_connector", None)
                else ()
            )
            non_offload = [n for n in names if n not in _OFFLOADING_CONNECTORS]
            if (
                non_offload
                and gdn_pool_layout.unified_kv_layout_enabled_for_architecture(arch)
            ):
                raise NotImplementedError(
                    "GLM-5.3-Flash unified KV+KDA pool does not yet support "
                    f"disaggregated KV transfer connectors ({non_offload})."
                )
        if (
            getattr(vllm_config, "speculative_config", None) is not None
            and getattr(vllm_config, "cache_config", None) is not None
        ):
            from vllm_torchtpu import gdn_pool_layout

            arch = getattr(model_config, "architecture", "")
            if not gdn_pool_layout.unified_kv_layout_enabled_for_architecture(arch):
                vllm_config.cache_config.enable_prefix_caching = False
                vllm_config.cache_config.mamba_cache_mode = "none"
        index_topk = getattr(text_config, "index_topk", None)
        impl = glm53_mla_impl(text_config)
        if impl == MLA_IMPL_DSA:
            cache_config = getattr(vllm_config, "cache_config", None)
            if (
                cache_config is not None
                and str(getattr(cache_config, "cache_dtype", "auto")).lower() == "auto"
                and index_topk is not None
            ):
                cache_config.cache_dtype = "fp8"
                logger.info_once("Using fp8 KV cache for GLM-5.3-Flash (dsa).")
                spec_config = getattr(vllm_config, "speculative_config", None)
                if (
                    spec_config is not None
                    and getattr(spec_config, "method", None) != "mtp"
                    and hasattr(spec_config, "kv_cache_dtype")
                    and spec_config.kv_cache_dtype is None
                ):
                    spec_config.kv_cache_dtype = "auto"
            _verify_dsa_config(vllm_config)
        elif index_topk is not None:
            dense_exact_len = int(index_topk)
            if getattr(text_config, "index_kpool_always_select_tail", True):
                dense_exact_len += int(getattr(text_config, "index_kpool", 1)) - 1
            if model_config.max_model_len > dense_exact_len:
                logger.warning_once(
                    "GLM-5.3-Flash runs its MLA layers as dense absorbed attention "
                    "on TPU. This matches the checkpoint's sparse attention only "
                    "up to %d tokens; longer sequences (max_model_len=%d) "
                    "attend to every earlier token instead of the indexer's "
                    "top-k selection.",
                    dense_exact_len,
                    model_config.max_model_len,
                )


def _verify_dsa_config(vllm_config: VllmConfig) -> None:
    """Requirements of the "dsa" sparse-attention path."""
    from vllm_torchtpu import gdn_pool_layout

    model_config = vllm_config.model_config
    text_config = model_config.hf_text_config
    if getattr(text_config, "index_topk", None) is None:
        raise ValueError(
            "VLLM_TPU_GLM53_MLA_IMPL=dsa needs a checkpoint with a sparse "
            "attention indexer (index_topk)."
        )
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = str(getattr(cache_config, "cache_dtype", "auto")).lower()
    if cache_dtype not in _FP8_CACHE_DTYPES:
        raise ValueError(
            "VLLM_TPU_GLM53_MLA_IMPL=dsa requires --kv-cache-dtype fp8: the "
            f"sparse MLA kernel reads an fp8 latent cache (got {cache_dtype!r})."
        )
    parallel_config = vllm_config.parallel_config
    for name in ("decode_context_parallel_size", "prefill_context_parallel_size"):
        if int(getattr(parallel_config, name, 1) or 1) > 1:
            raise NotImplementedError(
                f"VLLM_TPU_GLM53_MLA_IMPL=dsa does not support {name} > 1."
            )
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        raise NotImplementedError(
            "VLLM_TPU_GLM53_MLA_IMPL=dsa does not yet support KV transfer or "
            "offloading connectors."
        )
    arch = getattr(model_config, "architecture", "")
    if not gdn_pool_layout.unified_kv_layout_enabled_for_architecture(arch):
        raise NotImplementedError(
            "VLLM_TPU_GLM53_MLA_IMPL=dsa requires the unified KV+KDA pool "
            "(TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL must not be disabled)."
        )
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
    if pp_size > 1:
        _verify_dsa_pipeline_stages(text_config, pp_size)
    logger.info_once(
        "GLM-5.3-Flash MLA layers run sparse attention (dsa): top-%d tokens "
        "from %d-token pools, plus the incomplete trailing pool.",
        int(text_config.index_topk),
        int(getattr(text_config, "index_kpool", 4) or 4),
    )


def _verify_dsa_pipeline_stages(text_config: Any, pp_size: int) -> None:
    """Under dsa, every pipeline stage must hold a sparse MLA layer."""
    from vllm.distributed.utils import get_pp_indices

    num_layers = int(text_config.num_hidden_layers)
    layer_types = list(getattr(text_config, "layer_types", None) or ())
    for rank in range(pp_size):
        start, end = get_pp_indices(num_layers, rank, pp_size)
        if not any(
            i < len(layer_types) and layer_types[i] != "linear_attention"
            for i in range(start, end)
        ):
            raise NotImplementedError(
                f"VLLM_TPU_GLM53_MLA_IMPL=dsa needs a sparse MLA layer on every "
                f"pipeline stage; stage {rank} of {pp_size} holds only KDA "
                f"layers {start}..{end - 1}."
            )

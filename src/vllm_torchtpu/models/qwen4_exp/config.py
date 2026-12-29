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
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from vllm.model_executor.models.config import Qwen4ExpForCausalLMConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY

from vllm_torchtpu import tpu_info
from vllm_torchtpu.additional_config_flags import (
    ATTN_BATCHED_RPA_KEY,
    ATTN_TOKAMAX_QSA_KEY,
    additional_config_bool,
)
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.gdn_pool_layout import unified_kv_layout_enabled_for_architecture
from vllm_torchtpu.layers.adapter.quantization.configs import should_quantize_on_load
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.raiden_store import (
    CompanionPoolSpec,
    is_local_dram_raiden_offload_config,
    register_companion_pool_spec_provider,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from transformers.configuration_utils import SubConfigSpec
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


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


# Compressed keys of a QSA index page are packed in pairs along axis 2.
_QSA_INDEX_POOL_PACKING = 2
_QSA_LAYER_TYPES = frozenset({"indexed_attention", "full_attention"})


def _sparse_qsa_owner_names(
    vllm_config: VllmConfig, *, include_draft: bool = True
) -> tuple[str, ...]:
    """Ordered ``main_attn_layer_name`` sequence matching ``QsaSideCaches.for_runner``.

    Target layers come first in ascending layer index order, followed by MTP
    draft layers when ``include_draft`` is True. Returns empty when the model
    runs dense QSA (``max_model_len <= indexer_budget``) or has no QSA layers.
    """
    model_config = vllm_config.model_config
    text_config = cast("Qwen4ExpTextConfig", model_config.hf_text_config)
    indexer_budget = text_config.indexer_budget
    max_model_len = model_config.max_model_len
    if (
        not isinstance(indexer_budget, int)
        or isinstance(indexer_budget, bool)
        or not isinstance(max_model_len, int)
        or isinstance(max_model_len, bool)
        or indexer_budget <= 0
        or max_model_len <= indexer_budget
    ):
        return ()

    layer_types = text_config.layer_types or ()
    owners = [
        f"model.layers.{idx}.self_attn.attn"
        for idx, layer_type in enumerate(layer_types)
        if layer_type in _QSA_LAYER_TYPES
    ]
    spec_config = vllm_config.speculative_config
    if include_draft and spec_config is not None and spec_config.method == "mtp":
        text_dict = text_config.to_dict()
        draft_layers = text_dict.get("mtp_num_hidden_layers")
        if not isinstance(draft_layers, int) or isinstance(draft_layers, bool):
            draft_layers = text_dict.get("num_nextn_predict_layers")
        if not isinstance(draft_layers, int) or isinstance(draft_layers, bool):
            draft_layers = 1
        owners.extend(
            f"mtp.layers.{idx}.self_attn.attn" for idx in range(int(draft_layers))
        )
    return tuple(owners)


def qwen4_exp_companion_pool_specs(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    *,
    kernel_block_size: int,
    device_block_size: int,
    skip_draft_kv: bool = False,
) -> tuple[CompanionPoolSpec, ...]:
    """Model-owned companion spec provider for Qwen4Exp sparse QSA index pools."""
    del kv_cache_config, device_block_size
    owner_names = _sparse_qsa_owner_names(vllm_config, include_draft=not skip_draft_kv)
    if not owner_names:
        return ()
    text_config = cast("Qwen4ExpTextConfig", vllm_config.model_config.hf_text_config)
    compress_ratio = text_config.indexer_compress_ratio
    index_head_dim = text_config.indexer_head_dim
    if (
        not isinstance(compress_ratio, int)
        or isinstance(compress_ratio, bool)
        or not isinstance(index_head_dim, int)
        or isinstance(index_head_dim, bool)
        or compress_ratio <= 0
        or index_head_dim <= 0
    ):
        return ()
    tokens_per_pair = compress_ratio * _QSA_INDEX_POOL_PACKING
    if kernel_block_size <= 0 or kernel_block_size % tokens_per_pair != 0:
        raise ValueError(
            "TPURaidenOffloadingConnector: QSA companion index pool requires "
            f"kernel_block_size ({kernel_block_size}) to be a positive multiple "
            f"of compress_ratio * {_QSA_INDEX_POOL_PACKING} ({tokens_per_pair})"
        )
    per_kernel_page_shape = (
        kernel_block_size // tokens_per_pair,
        _QSA_INDEX_POOL_PACKING,
        index_head_dim,
    )
    return (
        CompanionPoolSpec(
            name="qsa_index_pool",
            owner_names=owner_names,
            per_kernel_page_shape=per_kernel_page_shape,
            dtype_name="bfloat16",
        ),
    )


def _is_supported_qwen4_raiden_offload(vllm_config: VllmConfig) -> bool:
    """Admits only an explicit local layer-major TPURaidenOffloadingConnector.

    Rejects bare or combined --kv-offloading-size (vLLM overwrites or
    synthesizes the connector after model checks), prefill/decode
    disaggregation, MultiConnector, global_registry_address, storage tiers
    (raiden_storage_path or RAIDEN_STORAGE_PATH), skip_draft_kv, non-unit
    chunks, and block-major pools.
    """
    return (
        vllm_config.cache_config.kv_offloading_size is None
        and is_local_dram_raiden_offload_config(vllm_config.kv_transfer_config)
        and unified_kv_layout_enabled_for_architecture(
            vllm_config.model_config.architecture
        )
        and not unified_block_major_enabled(vllm_config)
    )


def _verify_sparse_qsa_index_pool(vllm_config: VllmConfig) -> None:
    """Rejects what the sparse QSA index pool does not support yet.

    The index pool is a side tensor next to the KV block pool: its bytes come
    out of the KV cache budget and its pages follow KV block copies.
    """
    model_config = vllm_config.model_config
    has_mamba_layers = "linear_attention" in (
        model_config.hf_text_config.layer_types or ()
    )
    # Outside the unified pool a hybrid model pins its own block count, which
    # leaves no room for the index pool.
    if has_mamba_layers and not unified_kv_layout_enabled_for_architecture(
        model_config.architecture
    ):
        raise NotImplementedError(
            "Qwen4Exp sparse QSA with linear_attention layers needs the unified "
            "KV pool; unset TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0."
        )
    kv_transfer = vllm_config.kv_transfer_config
    if _is_supported_qwen4_raiden_offload(vllm_config):
        return
    # DecodeBench fills the KV pool with synthetic data and its outputs are not
    # meaningful, so it may run with an index pool that stays zero.
    has_kv_connector = (
        kv_transfer is not None and kv_transfer.kv_connector != "DecodeBenchConnector"
    )
    # vLLM turns --kv-offloading-size into a connector only after this check.
    if has_kv_connector or vllm_config.cache_config.kv_offloading_size is not None:
        raise NotImplementedError(
            "Qwen4Exp sparse QSA keeps its index keys outside the KV block "
            "pool, where generic KV transfer and offload connectors do not see "
            "them; use an explicit local TPURaidenOffloadingConnector "
            "(kv_both, cpu_bytes_to_use, skip_draft_kv off, without "
            "--kv-offloading-size) or remove the connector."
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


logger = init_logger(__name__)

ONLINE_FP8_KEY = "tpu_online_fp8"
# The FP8 checkpoint keeps the QSA projections in BF16
# (`modules_to_not_convert`). On chips whose MXU multiplies FP8 natively,
# `qkv_proj` and `o_proj` are quantized to FP8 at load instead; the indexer's
# `index_qk_proj` and every GDN projection stay BF16.
QSA_ONLINE_FP8_TARGETS = ("*.self_attn.qkv_proj", "*.self_attn.o_proj")
# Matches the single QSA layer built under `prefix="mtp"` by `Qwen4ExpMTP` (mtp.py).
_MTP_QSA_ATTENTION_PREFIX = "mtp.layers.0.self_attn"
# Checkpoints name the text model `model.language_model.`; the model's
# `hf_to_vllm_mapper` renames it to `model.`, which the quant config then sees.
_CHECKPOINT_TEXT_PREFIX = "model.language_model."
_QKV_SHARDS = ("q_proj", "k_proj", "v_proj")


def qsa_online_fp8_config(*, exclude_mtp: bool = False) -> dict[str, object]:
    """The `tpu_online_fp8` setting that converts only the QSA projections."""
    config: dict[str, object] = {
        "enabled": True,
        "targets": list(QSA_ONLINE_FP8_TARGETS),
        "weight_scheme": "per_channel",
    }
    if exclude_mtp:
        config["exclude"] = ["mtp.*"]
    return config


def _qsa_attention_prefixes(layer_types: list[str] | None) -> list[str]:
    """The model prefixes of the QSA (`indexed_attention`) attention modules."""
    return [
        f"model.layers.{i}.self_attn"
        for i, layer_type in enumerate(layer_types or ())
        if layer_type == "indexed_attention"
    ]


def checkpoint_keeps_qsa_projections_bf16(
    quant_cfg: Mapping[str, object] | None, attention_prefixes: list[str]
) -> bool:
    """Whether an FP8-serialized checkpoint stores every QSA projection in BF16.

    Reads the exclusion list the way `VllmFp8Config` does (`ignored_layers`,
    else `modules_to_not_convert`) and matches it as `is_layer_skipped` does:
    exact names, with `qkv_proj` skipped through its fused name or all of its
    q/k/v shards. Without that, `resolve_online_fp8` rejects the targets.
    """
    if not quant_cfg or quant_cfg.get("quant_method") != "fp8":
        return False
    ignored = (
        quant_cfg.get("ignored_layers") or quant_cfg.get("modules_to_not_convert") or ()
    )
    if not isinstance(ignored, (list, tuple)):
        return False
    names = {
        name.replace(_CHECKPOINT_TEXT_PREFIX, "model.", 1)
        if name.startswith(_CHECKPOINT_TEXT_PREFIX)
        else name
        for name in ignored
        if isinstance(name, str)
    }
    return all(
        f"{attn}.o_proj" in names
        and (
            f"{attn}.qkv_proj" in names
            or all(f"{attn}.{shard}" in names for shard in _QKV_SHARDS)
        )
        for attn in attention_prefixes
    )


def _qsa_projections_quantized_on_load(attention_prefixes: list[str]) -> bool:
    """Whether `QUANTIZE_ON_LOAD_PREFIXES` already selects any QSA projection."""
    return any(
        should_quantize_on_load(f"{attn}.{proj}")
        for attn in attention_prefixes
        for proj in ("qkv_proj", "o_proj")
    )


def default_qsa_online_fp8(vllm_config: VllmConfig) -> None:
    """Turns on load-time FP8 for the QSA projections of an FP8 checkpoint.

    Only for a model with QSA layers whose FP8 checkpoint stores those
    projections in BF16, on a chip with a native FP8 MXU, and never over an
    explicit `tpu_online_fp8` setting (including a disabled one) or a
    `QUANTIZE_ON_LOAD_PREFIXES` that already selects them. When MTP drafting is
    enabled, the wildcard targets also convert the draft's BF16 QSA projections
    unless those projections are already FP8 or selected by
    `QUANTIZE_ON_LOAD_PREFIXES`, in which case `mtp.*` is excluded so draft
    initialization does not collide. The chip comes from the accelerator type,
    so this host-side check never opens the TPU.
    """
    model_config = vllm_config.model_config
    additional_config = vllm_config.additional_config
    if (
        model_config.quantization != "fp8"
        or not isinstance(additional_config, dict)
        or ONLINE_FP8_KEY in additional_config
    ):
        return
    attention_prefixes = _qsa_attention_prefixes(
        model_config.hf_text_config.layer_types
    )
    quant_cfg = model_config.model_arch_config.quantization_config
    if (
        not attention_prefixes
        or not checkpoint_keeps_qsa_projections_bf16(quant_cfg, attention_prefixes)
        or _qsa_projections_quantized_on_load(attention_prefixes)
    ):
        return
    spec_config = vllm_config.speculative_config
    exclude_mtp = (
        spec_config is not None
        and spec_config.method == "mtp"
        and (
            not checkpoint_keeps_qsa_projections_bf16(
                quant_cfg, [_MTP_QSA_ATTENTION_PREFIX]
            )
            or _qsa_projections_quantized_on_load([_MTP_QSA_ATTENTION_PREFIX])
        )
    )
    tpu_type = tpu_info.get_tpu_type()
    if not tpu_info.is_matmul_supported(tpu_type, "float8_e4m3fn", "float8_e4m3fn"):
        return
    additional_config[ONLINE_FP8_KEY] = qsa_online_fp8_config(exclude_mtp=exclude_mtp)
    logger.info(
        "Qwen4Exp FP8 checkpoint on %s: quantizing the BF16 QSA qkv_proj and "
        "o_proj%s to FP8 at load (set --additional-config "
        '\'{"%s": {"enabled": false}}\' to keep them BF16).',
        tpu_type,
        " (excluding mtp.*)" if exclude_mtp else "",
        ONLINE_FP8_KEY,
    )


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
    if draft_config.architecture != "Qwen4ExpMTP":
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU requires draft architecture 'Qwen4ExpMTP', "
            f"got {draft_config.architecture!r}."
        )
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
    if parallel_config.enable_hc_sp and parallel_config.tensor_parallel_size > 1:
        # Target aux hidden_states are sequence-sharded across TP ranks before
        # sp_all_gather; Qwen4ExpMTP expects unsharded [num_tokens, hc_count*H].
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support --enable-hc-sp yet."
        )
    if vllm_config.cache_config.kv_offloading_size is not None:
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU does not support --kv-offloading-size; "
            "configure an explicit TPURaidenOffloadingConnector instead."
        )
    if vllm_config.kv_transfer_config is not None and not (
        _is_supported_qwen4_raiden_offload(vllm_config)
    ):
        raise NotImplementedError(
            "Qwen4Exp MTP on TPU supports KV transfer only with an explicit "
            "local TPURaidenOffloadingConnector (kv_both, cpu_bytes_to_use, "
            "skip_draft_kv off, without --kv-offloading-size)."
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


# tokamax QSA's grouped-prefill kernel (group_union_pallas_tc) requires this
# (sublanes, lanes) int32 VREG tiling.
_TOKAMAX_QSA_INT32_TILING = (8, 128)


def _verify_tokamax_qsa_hardware(vllm_config: VllmConfig) -> None:
    """Rejects opt-in tokamax QSA on TPUs whose int32 tiling it does not support."""
    if not additional_config_bool(vllm_config, ATTN_TOKAMAX_QSA_KEY):
        return
    tiling = tpu_info.int32_sublane_tiling(tpu_info.get_tpu_type())
    if tiling is not None and tiling != _TOKAMAX_QSA_INT32_TILING:
        raise NotImplementedError(
            f"additional_config[{ATTN_TOKAMAX_QSA_KEY!r}]=True requires a TPU "
            f"with int32 tiling {_TOKAMAX_QSA_INT32_TILING}, got {tiling}; "
            f"unset {ATTN_TOKAMAX_QSA_KEY} to use plain-XLA QSA."
        )


class TPUQwen4ExpConfig(Qwen4ExpForCausalLMConfig):
    """Upstream Qwen4Exp checks, plus the features the TPU model lacks yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen4ExpForCausalLMConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        text_config = cast("Qwen4ExpTextConfig", model_config.hf_text_config)
        parallel_config = vllm_config.parallel_config
        # vLLM admits --enable-hc-sp only on CUDA and ROCm. Therefore, we
        # create a hook that ensures enable_hc_sp is correctly respected.
        model_config.verify_with_parallel_config = functools.partial(
            _verify_with_parallel_config, model_config
        )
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
        has_sparse_qsa = bool(_sparse_qsa_owner_names(vllm_config))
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
        if has_sparse_qsa:
            _verify_sparse_qsa_index_pool(vllm_config)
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
        # Also checked at TpuPlatform startup; kept for direct model-config callers.
        additional_config_bool(vllm_config, ATTN_BATCHED_RPA_KEY)
        _verify_tokamax_qsa_hardware(vllm_config)
        _verify_parallel_config(parallel_config)
        default_qsa_online_fp8(vllm_config)


register_companion_pool_spec_provider("qwen4_exp_text", qwen4_exp_companion_pool_specs)
register_companion_pool_spec_provider("qwen4_moe_text", qwen4_exp_companion_pool_specs)

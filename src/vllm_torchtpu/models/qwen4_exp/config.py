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

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import Qwen4ExpForCausalLMConfig

from vllm_torchtpu import tpu_info
from vllm_torchtpu.block_major_pool import unified_block_major_enabled
from vllm_torchtpu.gdn_pool_layout import unified_kv_layout_enabled_for_architecture
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ONLINE_FP8_KEY = "tpu_online_fp8"
# The FP8 checkpoint keeps the QSA projections in BF16
# (`modules_to_not_convert`). On chips whose MXU multiplies FP8 natively,
# `qkv_proj` and `o_proj` are quantized to FP8 at load instead; the indexer's
# `index_qk_proj` and every GDN projection stay BF16.
QSA_ONLINE_FP8_TARGETS = ("*.self_attn.qkv_proj", "*.self_attn.o_proj")
# `pltpu.ChipVersion` values of the chips with a native FP8 MXU.
_NATIVE_FP8_CHIPS = frozenset({"7", "7x", "8i"})


def qsa_online_fp8_config() -> dict[str, object]:
    """The `tpu_online_fp8` setting that converts only the QSA projections."""
    return {
        "enabled": True,
        "targets": list(QSA_ONLINE_FP8_TARGETS),
        "weight_scheme": "per_channel",
    }


def native_fp8_tpu_type(tpu_type: str | None) -> bool:
    """Whether an accelerator type names a chip with a native FP8 MXU.

    Accepts the forms `tpu_info.parse_chip_version` does ("tpu7x-8",
    "v7x-16", "tpu8i-4") and normalizes the same way, but answers False for a
    type it does not know instead of raising.
    """
    if not tpu_type:
        return False
    name = tpu_type.strip().lower().split("-")[0].removeprefix("tpu")
    return {"v7x": "7x"}.get(name, name) in _NATIVE_FP8_CHIPS


def default_qsa_online_fp8(vllm_config: VllmConfig) -> None:
    """Turns on load-time FP8 for the QSA projections of an FP8 checkpoint.

    Only on a chip with a native FP8 MXU, and never over an explicit
    `tpu_online_fp8` setting (including a disabled one). The chip comes from
    the accelerator type, so this host-side check never opens the TPU.
    """
    additional_config = vllm_config.additional_config
    if (
        vllm_config.model_config.quantization != "fp8"
        or not isinstance(additional_config, dict)
        or ONLINE_FP8_KEY in additional_config
    ):
        return
    tpu_type = tpu_info.get_tpu_type()
    if not native_fp8_tpu_type(tpu_type):
        return
    additional_config[ONLINE_FP8_KEY] = qsa_online_fp8_config()
    logger.info(
        "Qwen4Exp FP8 checkpoint on %s: quantizing the BF16 QSA qkv_proj and "
        "o_proj to FP8 at load (set --additional-config "
        '\'{"%s": {"enabled": false}}\' to keep them BF16).',
        tpu_type,
        ONLINE_FP8_KEY,
    )


class TPUQwen4ExpConfig(Qwen4ExpForCausalLMConfig):
    """Upstream Qwen4Exp checks, plus the features the TPU model lacks yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        Qwen4ExpForCausalLMConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        text_config = model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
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
        default_qsa_online_fp8(vllm_config)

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
from vllm.model_executor.models.config import (
    DeepseekV4ForCausalLMConfig,
    Gemma4Config,
    VerifyAndUpdateConfig,
)

from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.gqa_head_padding import update_gqa_head_padding_config
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_KIMI_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiLinearForCausalLM"
_KIMI_K3_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiK3ForConditionalGeneration"
_DSV4_MODEL = "vllm_torchtpu.models.vllm.deepseek_v4:DeepseekV4ForCausalLM"
_K3_DSPARK_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:K3DSparkForCausalLM"
_DSV4_DSPARK_MODEL = (
    "vllm_torchtpu.models.vllm.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM"
)
_QWEN35_MTP_MODEL = "vllm_torchtpu.models.vllm.qwen3_5_mtp:Qwen3_5MTP"
_QWEN35_MOE_MTP_MODEL = "vllm_torchtpu.models.vllm.qwen3_5_mtp:Qwen3_5MoeMTP"
_QWEN4_EXP_MODEL = "vllm_torchtpu.models.qwen4_exp.model:Qwen4ExpForCausalLM"
_OLMO35_MODEL = "vllm_torchtpu.models.olmo35.model:Olmo35ForCausalLM"


class _TPUKimiK3Config(VerifyAndUpdateConfig):
    """Keep K3 MXFP4 checkpoints on TPU's packed-weight loader."""


class _TPUQwen2Config(VerifyAndUpdateConfig):
    """Pad Qwen2 GQA query heads per KV group when heads % tp_size != 0."""

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        update_gqa_head_padding_config(
            vllm_config.model_config,
            vllm_config.parallel_config,
        )


class _TPUGemma4Config(Gemma4Config):
    """Run Gemma 4's vision encoder with `--mm-encoder-tp-mode weights`.

    In the data mode, Gemma 4 encodes with vLLM's eager
    `_dp_execute_and_gather`, whose all-gather fails on TPU. vLLM v0.33.0 ran
    Gemma 4 with the weights mode, before it supported the data mode.
    """

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        Gemma4Config.verify_and_update_config(vllm_config)
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None
        if multimodal_config.mm_encoder_tp_mode != "data":
            return
        # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4004):
        # Remove once Gemma 4's data-parallel encoding works on TPU, on both
        # paths: the eager `_dp_execute_and_gather` (with `cudagraph_mm_encoder`
        # off, vLLM's default) and `MMEncoderManager`, which needs encoder
        # capture axes support.
        logger.warning_once(
            "Gemma 4's data-parallel vision encoder does not run on TPU yet. "
            "Falling back to `--mm-encoder-tp-mode weights`."
        )
        multimodal_config.mm_encoder_tp_mode = "weights"


class _TPUDeepseekV4Config(DeepseekV4ForCausalLMConfig):
    """Turn `tpu_rope_in_graph` off while DeepSeek-V4's kernels read the table.

    The Raiden layout fingerprint and offload namespace record the setting as
    the rotary mode of the stored K.
    """

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        DeepseekV4ForCausalLMConfig.verify_and_update_config(vllm_config)
        if not rope_in_graph_flag.in_graph_enabled(vllm_config):
            return
        # Lazy: `rope_in_graph` imports vLLM's rotary layers.
        from vllm.model_executor.layers import rotary_embedding

        from vllm_torchtpu import rope_in_graph

        # TODO(#2747): remove this class once the rotary class has an in-graph
        # spec.
        entry = rope_in_graph.rope_class_registry()[
            rotary_embedding.DeepseekV4ScalingRotaryEmbedding
        ]
        if entry.build_spec is not None:
            return
        logger.warning_once(
            "DeepSeek-V4's rotary kernels read the precomputed RoPE table. "
            "Falling back to `tpu_rope_in_graph=false`."
        )
        vllm_config.additional_config[rope_in_graph_flag.KEY] = False


def register_models() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.layers.adapter.quantization import register_tpu_quant_config
    from vllm_torchtpu.models.inkling2_mini.hf_config import (
        register_inkling2_loop_hf_config,
    )
    from vllm_torchtpu.models.inkling2_mini.quant import (
        INKLING2_LOOP_QUANT_METHOD,
        TPUInkling2LoopQuantConfig,
    )
    from vllm_torchtpu.models.inkling_2_small.config import INKLING2_QUANT_METHOD
    from vllm_torchtpu.models.inkling_2_small.hf_config import (
        register_inkling2_hf_config,
    )
    from vllm_torchtpu.models.inkling_2_small.quant import TPUInkling2QuantConfig
    from vllm_torchtpu.models.olmo35.config import (
        TPUOlmo35Config,
        register_olmo35_config,
    )
    from vllm_torchtpu.models.qwen4_exp.config import (
        QWEN4_MOE_ARCHITECTURES,
        TPUQwen4ExpConfig,
        register_qwen4_moe_hf_config,
    )

    ModelRegistry.register_model("KimiLinearForCausalLM", _KIMI_MODEL)
    ModelRegistry.register_model("KimiK3ForConditionalGeneration", _KIMI_K3_MODEL)
    ModelRegistry.register_model("DeepseekV4ForCausalLM", _DSV4_MODEL)
    ModelRegistry.register_model("K3DSparkModel", _K3_DSPARK_MODEL)
    ModelRegistry.register_model("DSparkDraftModel", _DSV4_DSPARK_MODEL)
    # The Qwen3.5 MTP drafts, so a pipeline-parallel producer can load them.
    ModelRegistry.register_model("Qwen3_5MTP", _QWEN35_MTP_MODEL)
    ModelRegistry.register_model("Qwen3_5MoeMTP", _QWEN35_MOE_MTP_MODEL)
    ModelRegistry.register_model("Qwen4ExpForCausalLM", _QWEN4_EXP_MODEL)
    # The released checkpoint declares the vision-language arch; serve it with
    # the text-only model.
    ModelRegistry.register_model("Qwen4ExpForConditionalGeneration", _QWEN4_EXP_MODEL)
    # transformers has no OLMo 3.5 config class; register ours for
    # `model_type: olmo35` and Ai2's release format (`model_type: olmo3moe`,
    # `Olmo3MoeForCausalLM`).
    register_olmo35_config()
    ModelRegistry.register_model("Olmo35ForCausalLM", _OLMO35_MODEL)
    ModelRegistry.register_model("Olmo3MoeForCausalLM", _OLMO35_MODEL)
    MODELS_CONFIG_MAP["KimiK3ForConditionalGeneration"] = _TPUKimiK3Config
    MODELS_CONFIG_MAP["Qwen4ExpForCausalLM"] = TPUQwen4ExpConfig
    MODELS_CONFIG_MAP["Qwen4ExpForConditionalGeneration"] = TPUQwen4ExpConfig
    # Qwen4-MoE checkpoints have the Qwen4Exp architecture under new names.
    register_qwen4_moe_hf_config()
    for architecture in QWEN4_MOE_ARCHITECTURES:
        ModelRegistry.register_model(architecture, _QWEN4_EXP_MODEL)
        MODELS_CONFIG_MAP[architecture] = TPUQwen4ExpConfig
    MODELS_CONFIG_MAP["Qwen2ForCausalLM"] = _TPUQwen2Config
    MODELS_CONFIG_MAP["Gemma4ForConditionalGeneration"] = _TPUGemma4Config
    MODELS_CONFIG_MAP["DeepseekV4ForCausalLM"] = _TPUDeepseekV4Config
    MODELS_CONFIG_MAP["Olmo35ForCausalLM"] = TPUOlmo35Config
    MODELS_CONFIG_MAP["Olmo3MoeForCausalLM"] = TPUOlmo35Config
    # Inkling-2-Mini (models/inkling2_mini) registers its model in its own
    # register(); its HF config needs transformers and its quant config JAX,
    # which that register() may not import.
    register_inkling2_loop_hf_config()
    register_tpu_quant_config(INKLING2_LOOP_QUANT_METHOD, TPUInkling2LoopQuantConfig)
    # Inkling-2-Small (models/inkling_2_small), the same way.
    register_inkling2_hf_config()
    register_tpu_quant_config(INKLING2_QUANT_METHOD, TPUInkling2QuantConfig)

    for architecture, module in (
        ("MuseSparkForCausalLM", "model"),
        ("MuseSparkForConditionalGeneration", "multimodal"),
    ):
        ModelRegistry.register_model(
            architecture,
            f"vllm_torchtpu.models.vllm.muse_spark.{module}:{architecture}",
        )

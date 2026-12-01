from typing import TYPE_CHECKING, Any

from vllm.config import ModelConfig
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    DeepseekV4ForCausalLMConfig,
    VerifyAndUpdateConfig,
)

from vllm_torchtpu import patch_registry

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_KIMI_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiLinearForCausalLM"
_KIMI_K3_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiK3ForConditionalGeneration"
_DSV4_MODEL = "vllm_torchtpu.models.vllm.deepseek_v4:DeepseekV4ForCausalLM"
_K3_DSPARK_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:K3DSparkForCausalLM"
_DSV4_DSPARK_MODEL = (
    "vllm_torchtpu.models.vllm.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM"
)
_DSV41_DSPARK_MODEL = (
    "vllm_torchtpu.models.vllm.deepseek_v41.v2.dspark:DSparkDeepseekV41ForCausalLM"
)


class _TPUKimiK3Config(VerifyAndUpdateConfig):
    """Keep K3 MXFP4 checkpoints on TPU's packed-weight loader."""


class _TPUDeepseekV41Config(DeepseekV4ForCausalLMConfig):
    uses_contiguous_pcp_layout: bool = True
    shares_engram_host_table_across_pcp: bool = True

    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        patch_registry.apply("platform_activation", model_config=model_config)
        DeepseekV4ForCausalLMConfig.verify_and_update_model_config(model_config)

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm_torchtpu.models.vllm.deepseek_v41.config import (
            verify_and_update_config,
        )

        verify_and_update_config(vllm_config)


def install_pcp_model_capabilities() -> None:
    """Install TPU PCP capability properties on ``ModelConfig``."""
    for attr_name in (
        "uses_contiguous_pcp_layout",
        "shares_engram_host_table_across_pcp",
    ):
        if not hasattr(VerifyAndUpdateConfig, attr_name):
            setattr(VerifyAndUpdateConfig, attr_name, False)

    MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"] = _TPUDeepseekV41Config

    def _uses_contiguous_pcp_layout(self: ModelConfig) -> bool:
        cfg_cls: Any = MODELS_CONFIG_MAP.get(self.architecture)
        return bool(cfg_cls is not None and cfg_cls.uses_contiguous_pcp_layout)

    def _shares_engram_host_table_across_pcp(self: ModelConfig) -> bool:
        cfg_cls: Any = MODELS_CONFIG_MAP.get(self.architecture)
        return bool(cfg_cls is not None and cfg_cls.shares_engram_host_table_across_pcp)

    for attr_name, getter in (
        ("uses_contiguous_pcp_layout", _uses_contiguous_pcp_layout),
        (
            "shares_engram_host_table_across_pcp",
            _shares_engram_host_table_across_pcp,
        ),
    ):
        if attr_name not in ModelConfig.__dict__:
            setattr(ModelConfig, attr_name, property(getter))


def register_models() -> None:
    from vllm.model_executor.models import ModelRegistry

    install_pcp_model_capabilities()
    v41_model = "vllm_torchtpu.models.vllm.deepseek_v41.v2.model"
    ModelRegistry.register_model("KimiLinearForCausalLM", _KIMI_MODEL)
    ModelRegistry.register_model("KimiK3ForConditionalGeneration", _KIMI_K3_MODEL)
    ModelRegistry.register_model("DeepseekV4ForCausalLM", _DSV4_MODEL)
    ModelRegistry.register_model(
        # Like upstream, one entry serves text and vision;
        # --language-model-only stubs out the tower.
        "DeepseekV41ForCausalLM",
        f"{v41_model}:DeepseekV41VLForCausalLM",
    )
    ModelRegistry.register_model("K3DSparkModel", _K3_DSPARK_MODEL)
    ModelRegistry.register_model("DSparkDraftModel", _DSV4_DSPARK_MODEL)
    ModelRegistry.register_model("DSparkV41DraftModel", _DSV41_DSPARK_MODEL)
    MODELS_CONFIG_MAP["KimiK3ForConditionalGeneration"] = _TPUKimiK3Config
    MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"] = _TPUDeepseekV41Config


install_pcp_model_capabilities()

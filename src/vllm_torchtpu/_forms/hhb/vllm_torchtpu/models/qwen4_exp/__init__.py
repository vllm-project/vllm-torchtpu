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
"""Qwen4Exp (Qwen3.8 Flash Next) on TPU.

Kept import-free (the model directory contract): `register()` names the
model, the MTP draft and the runner subclass by their "module:Class" paths,
and its config hook imports the config only when vLLM calls it.

The Qwen4Exp architectures are served by the experimental tier
(`experimental/`); the runner subclass registers the tier's runner-side
extensions (`experimental.hooks.register_runtime`).
"""

ARCHITECTURES = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")

_EXPERIMENTAL = "vllm_torchtpu.models.qwen4_exp.experimental"
_MODEL = f"{_EXPERIMENTAL}.model:Qwen4ExpForCausalLM"
_MTP_MODEL = f"{_EXPERIMENTAL}.mtp:Qwen4ExpMTP"
_RUNNER = f"{_EXPERIMENTAL}.runner.runner:Qwen38Runner"
_OFFLOAD_HOOKS = f"{_EXPERIMENTAL}.offload:get_offload_hooks"
_DMA_ROW_GATHER = f"{_EXPERIMENTAL}.pd_staging:dma_row_gather"
_KV_GROUP_SIZE_HOOK = f"{_EXPERIMENTAL}.config:ensure_kv_group_size_rule"


def register_offload_hooks() -> None:
    """Register lazy offload hooks without importing experimental code."""
    from vllm_torchtpu.offload.model_hooks import (  # noqa: PLC0415
        register_dma_row_gather,
    )
    from vllm_torchtpu.offload.model_hooks import (  # noqa: PLC0415
        register_offload_hooks as _register_offload_hooks,
    )

    _register_offload_hooks(ARCHITECTURES, _OFFLOAD_HOOKS)
    register_dma_row_gather(_DMA_ROW_GATHER)


def register_kv_connectors() -> None:
    """Register lazy KV connector specs without importing experimental code."""
    from vllm_torchtpu.distributed.kv_transfer import (  # noqa: PLC0415
        connector_names,
    )

    register_connector = getattr(
        connector_names, "register_supported_tpu_kv_connector", None
    )
    if register_connector is None:
        return
    try:
        register_connector(
            "Qwen4ExpRaidenConnector",
            module_path=f"{_EXPERIMENTAL}.pd_connector",
            class_name="Qwen4ExpRaidenConnector",
        )
    except TypeError:
        register_connector("Qwen4ExpRaidenConnector")


def register_kv_group_size_hook() -> None:
    """Register lazy KV group-size hook without importing experimental code."""
    import importlib  # noqa: PLC0415

    try:
        kv_group_size = importlib.import_module("vllm_torchtpu.kv_group_size")
    except ImportError:
        return
    register_hook = getattr(kv_group_size, "register_kv_group_size_hook", None)
    if callable(register_hook):
        register_hook(ARCHITECTURES, _KV_GROUP_SIZE_HOOK)


def register() -> None:
    """Register Qwen4Exp architectures, config hook, MTP draft, and runner."""
    from vllm.model_executor.models import ModelRegistry  # noqa: PLC0415
    from vllm.model_executor.models.config import (  # noqa: PLC0415
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.distributed.pcp import (  # noqa: PLC0415
        register_whole_step_pcp_architectures,
    )
    from vllm_torchtpu.runner.model_runner_registry import (  # noqa: PLC0415
        register_model_runner,
    )

    register_offload_hooks()
    register_kv_connectors()
    register_kv_group_size_hook()
    register_whole_step_pcp_architectures(*ARCHITECTURES)

    class TPUQwen4ExpConfigHook(VerifyAndUpdateConfig):
        """Runs the experimental tier's config hook, imported on first use."""

        @staticmethod
        def verify_and_update_config(vllm_config: object) -> None:
            from vllm_torchtpu.models.qwen4_exp.experimental.config import (  # noqa: PLC0415, TID251
                TPUQwen4ExpConfig,
            )

            TPUQwen4ExpConfig.verify_and_update_config(vllm_config)

    # The released checkpoint declares the vision-language arch; serve it with
    # the text-only model.
    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUQwen4ExpConfigHook
    # Upstream's speculative config maps qwen4_exp to this MTP architecture.
    ModelRegistry.register_model("Qwen4ExpMTP", _MTP_MODEL)
    # The worker builds the experimental runner subclass for these architectures.
    register_model_runner(_RUNNER, *ARCHITECTURES)

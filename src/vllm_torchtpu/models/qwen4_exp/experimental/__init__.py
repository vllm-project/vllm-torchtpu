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
# pyrefly: ignore-errors
"""Experimental-tier Qwen3.8-Flash-Next model-owned kernels and ops.

Model-owned kernels, ops and layers. It serves the Qwen4Exp architectures and
is its own model directory: once `models.MODEL_DIRECTORIES` lists
`qwen4_exp.experimental` after `qwen4_exp`, its `register()` runs later and
wins for the same architectures.

Kept import-free (the model directory contract): `register()` names the model
and the MTP draft by their "module:Class" paths, registers the tier's model
adapter through functions that import `hooks` on first use, and its config
hook imports `config` only when vLLM calls it. The runner registers the rest
(`hooks.register_runtime`) at the start of the stock runner's `__init__`.
"""

ARCHITECTURES = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")

_PACKAGE = "vllm_torchtpu.models.qwen4_exp.experimental"
_MODEL = f"{_PACKAGE}.model:Qwen4ExpForCausalLM"
_MTP_MODEL = f"{_PACKAGE}.mtp:Qwen4ExpMTP"


def _make_adapter(runner):
    """The tier's model adapter (inputs, cache, runner hooks)."""
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import make_adapter

    return make_adapter(runner)


def _setup_runner(vllm_config) -> None:
    """Bind the worker's plan and register the runtime extensions, before
    the runner builds."""
    from vllm_torchtpu.models.qwen4_exp.experimental.hooks import setup_runner

    setup_runner(vllm_config)


def register() -> None:
    """Register the Qwen4Exp architectures, their config hook, the MTP draft
    architecture and the model adapter."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    class TPUQwen4ExpConfigHook(VerifyAndUpdateConfig):
        """Runs the tier's config hook, imported on first use."""

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            from vllm_torchtpu.models.qwen4_exp.experimental.config import (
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
    # The stock runner takes the tier's adapter for these architectures.
    register_model_adapter(ARCHITECTURES, _make_adapter, setup=_setup_runner)


def shared_features(vllm_config) -> dict:
    """The default-off shared features (`vllm_torchtpu.model_features`) the
    served profile turns on, for the Qwen4Exp architectures only; the profile
    is read lazily from the tier's model plan."""
    if vllm_config.model_config.architecture not in ARCHITECTURES:
        return {}
    from vllm_torchtpu.models.qwen4_exp.experimental.plan import (
        shared_features as plan_shared_features,
    )

    return plan_shared_features(vllm_config)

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


def register() -> None:
    """Register the Qwen4Exp architectures, their config hook, the MTP draft
    architecture and the runner subclass."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.runner.model_runner_registry import register_model_runner

    class TPUQwen4ExpConfigHook(VerifyAndUpdateConfig):
        """Runs the experimental tier's config hook, imported on first use."""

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
    # The worker builds the experimental runner subclass for these architectures.
    register_model_runner(_RUNNER, *ARCHITECTURES)


def shared_features(vllm_config) -> dict:
    """The default-off shared features (`vllm_torchtpu.model_features`) the
    served profile turns on, for the Qwen4Exp architectures only; the profile
    is read lazily from the experimental model plan."""
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return {}
    from vllm_torchtpu.models.qwen4_exp.experimental.plan import (
        shared_features as plan_shared_features,
    )

    return plan_shared_features(vllm_config)

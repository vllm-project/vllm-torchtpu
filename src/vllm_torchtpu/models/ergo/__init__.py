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
"""Amazon Ergo (`ErgoForCausalLM`) on TPU.

Kept import-free: `register()` runs at plugin load in every process, and the
registry imports `model` lazily by its module path. The checkpoint's config
class, its quant method and the `ergo` reasoning parser are registered from
`models/vllm.register_models()`, which may import transformers, vLLM's
reasoning registry and the TPU quantization package.
"""

_ARCHITECTURES = frozenset({"ErgoForCausalLM"})


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.ergo.config import TPUErgoConfig

    ModelRegistry.register_model(
        "ErgoForCausalLM", "vllm_torchtpu.models.ergo.model:ErgoForCausalLM"
    )
    MODELS_CONFIG_MAP["ErgoForCausalLM"] = TPUErgoConfig


def shared_features(vllm_config) -> dict:
    if _ARCHITECTURES.isdisjoint(vllm_config.model_config.architectures):
        return {}
    # Upstream serves Ergo with strict thinking on: while a request reasons,
    # `<ctrl2>` is its only special token, and not as its first token.
    return {"strict_thinking_start": "<ctrl1>", "strict_thinking_end": "<ctrl2>"}

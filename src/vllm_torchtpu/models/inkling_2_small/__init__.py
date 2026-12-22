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
"""thinkingmachines/Inkling-2-Small: the supported model package (see README.md).

Kept import-free: ``register()`` runs at plugin load in every process. The HF
config classes and the ``inkling2`` quant config import transformers and
JAX, so ``models/vllm.register_models()`` registers them.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.inkling_2_small.config import TPUInkling2Config
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    # The checkpoint declares the vision-language architecture; the text-only
    # model serves it and skips the vision tower's and MTP weights.
    ModelRegistry.register_model(
        "Inkling2ForConditionalGeneration",
        "vllm_torchtpu.models.inkling_2_small.model:Inkling2ForConditionalGeneration",
    )
    MODELS_CONFIG_MAP["Inkling2ForConditionalGeneration"] = TPUInkling2Config
    register_model_adapter(
        ["Inkling2ForConditionalGeneration"], _replica_rebalance_hooks
    )


def _replica_rebalance_hooks(runner):
    """Runner hooks that move each EP group's hottest experts into its
    replicated slots (``inkling2_mini/expert_rebalance.py``)."""
    from vllm_torchtpu.models.inkling2_mini.expert_rebalance import RebalanceHooks

    return RebalanceHooks()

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
"""GLM-Loop inference on TPU.

Kept import-free: ``register()`` and ``shared_features()`` run at plugin load
in every process, and the registry imports model and experimental modules
lazily on first use.
"""

from typing import Any

_ARCHITECTURES = frozenset({"GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"})
_MOE_EXCHANGE_MODULE = (
    "vllm_torchtpu.models.glm_loop.experimental.parallel.moe_exchange"
)


def _setup_runner(vllm_config: Any) -> None:
    from .experimental import hooks

    hooks.setup_runner(vllm_config)


def _make_hooks(runner: Any) -> Any:
    from .experimental import hooks

    return hooks.make_hooks(runner)


def _requested_profile(vllm_config: Any) -> str | None:
    additional = getattr(vllm_config, "additional_config", None)
    plan = additional.get("model_plan") if isinstance(additional, dict) else None
    if isinstance(plan, dict):
        profile = plan.get("profile")
        if isinstance(profile, str) and profile:
            return profile
    return None


def shared_features(vllm_config: Any) -> dict[str, Any]:
    """Turn on GLM-Loop's FP8 MoE exchange module for Folded PP4 Prefill.

    Reads only process-invariant ``vllm_config`` fields (never environment
    variables or experimental imports). Returns ``{}`` for every unrelated
    model and for non-PP4 configs.
    """
    model_config = getattr(vllm_config, "model_config", None)
    architectures = getattr(model_config, "architectures", None) or ()
    if _ARCHITECTURES.isdisjoint(architectures):
        return {}
    profile = _requested_profile(vllm_config)
    if profile == "baseline":
        return {}
    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = getattr(parallel, "pipeline_parallel_size", 1)
    if profile == "prefill-pp4-dp4" or (profile is None and pp_size == 4):
        return {"moe_exchange_module": _MOE_EXCHANGE_MODULE}
    return {}


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    ModelRegistry.register_model(
        "GlmLoopForCausalLM",
        "vllm_torchtpu.models.glm_loop.model:GlmLoopForCausalLM",
    )
    ModelRegistry.register_model(
        "GlmLoopForConditionalGeneration",
        "vllm_torchtpu.models.glm_loop.model:GlmLoopForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_torchtpu.models.glm_loop.mtp:GlmLoopMTP",
    )
    for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
        MODELS_CONFIG_MAP[architecture] = TPUGlmLoopConfig
    register_model_adapter(
        ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"),
        _make_hooks,
        setup=_setup_runner,
    )

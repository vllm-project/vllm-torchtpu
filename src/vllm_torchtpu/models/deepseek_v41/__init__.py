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
"""DeepSeek-V4.1 model directory for TPU.

Kept stdlib-only and import-free per `docs/developers_guide/model_directories.md`
so plugin load and runner startup do not eagerly import framework or model code.

The experimental track's model (`experimental/`), runner hooks and plan are
reached only through ``"module:Class"`` paths or imports inside functions.
"""

from typing import Any

_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLM"})
# The runner sees the registered class's name for the vision wrapper.
_RUNNER_ARCHITECTURES = (*_ARCHITECTURES, "DeepseekV41VLForCausalLM")
_EXPERIMENTAL = "vllm_torchtpu.models.deepseek_v41.experimental"
# Like upstream, one entry serves text and vision; --language-model-only stubs
# out the tower.
_MODEL = f"{_EXPERIMENTAL}.v2.model:DeepseekV41VLForCausalLM"
_DSPARK_MODEL = f"{_EXPERIMENTAL}.v2.dspark:DSparkDeepseekV41ForCausalLM"


def _make_runner_hooks(runner: Any) -> Any:
    from .experimental import runner_hooks

    return runner_hooks.make_runner_hooks(runner)


def _setup_runner(vllm_config: Any) -> None:
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    from .experimental import plan, runner_hooks

    plan.bind(vllm_config)
    # The plan's feature values change graphs; the sources are hashed through
    # _RUNTIME_CACHE_KEY_PATHS.
    register_compile_cache_key("deepseek_v41", env_factors=plan.compile_key_factors)
    runner_hooks.setup_runner(vllm_config)


def _verify_and_update_config(vllm_config: Any) -> None:
    from .experimental.config import verify_and_update_config

    verify_and_update_config(vllm_config)


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    # Keep vLLM's model-config hook for the architecture (it names the FP8
    # checkpoints' quant method) and replace its serving-config hook.
    base = MODELS_CONFIG_MAP.get("DeepseekV41ForCausalLM", VerifyAndUpdateConfig)
    if getattr(base, "_tpu_deepseek_v41", False):
        base = base.__base__
    hook = type(
        "TPUDeepseekV41Config",
        (base,),
        {
            "verify_and_update_config": staticmethod(_verify_and_update_config),
            "_tpu_deepseek_v41": True,
        },
    )
    ModelRegistry.register_model("DeepseekV41ForCausalLM", _MODEL)
    ModelRegistry.register_model("DSparkV41DraftModel", _DSPARK_MODEL)
    MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"] = hook
    register_model_adapter(
        _RUNNER_ARCHITECTURES,
        _make_runner_hooks,
        setup=_setup_runner,
    )


def shared_features(vllm_config: Any) -> dict:
    if _ARCHITECTURES.isdisjoint(vllm_config.model_config.architectures):
        return {}
    from .experimental import plan

    return plan.shared_features(vllm_config)

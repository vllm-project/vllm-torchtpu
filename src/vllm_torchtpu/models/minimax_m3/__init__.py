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
"""MiniMax M3 model directory (see README.md).

Import-free (the model directory contract): `register()` names the model,
the DSpark draft and the runner subclass by their "module:Class" paths, and
its config hook imports the experimental tier only when vLLM calls it. The
registrations that need model code (quant config) run from that hook and from
the runner (`experimental.hooks.register_runtime`); DCP across KV heads is
also registered here, framework-free, so the EngineCore sees it.
"""

ARCHITECTURES = (
    "MiniMaxM3SparseForCausalLM",
    # The released checkpoint declares the vision-language arch; serve it
    # with the text-only model.
    "MiniMaxM3SparseForConditionalGeneration",
)

_EXPERIMENTAL = "vllm_torchtpu.models.minimax_m3.experimental"
# Keep in sync with experimental.variants.VARIANTS["model"] / ["draft"].
_MODEL = f"{_EXPERIMENTAL}.model:MiniMaxM3SparseForCausalLM"
# The checkpoint's dspark/ draft; keep in sync with dspark.ARCHITECTURE.
_DSPARK_ARCHITECTURE = "DSparkMiniMaxDraftModel"
_DSPARK_MODEL = f"{_EXPERIMENTAL}.dspark:MiniMaxM3DSparkForCausalLM"
_RUNNER = f"{_EXPERIMENTAL}.runner:MiniMaxM3Runner"


def register() -> None:
    """Register the MiniMax M3 architectures, their config hook, the DSpark
    draft architecture and the runner subclass."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        VerifyAndUpdateConfig,
    )

    from vllm_torchtpu.distributed import dcp_architectures
    from vllm_torchtpu.kv_cache_dtypes import register_model_kv_cache_dtype
    from vllm_torchtpu.runner.model_runner_registry import register_model_runner

    class TPUMiniMaxM3ConfigHook(VerifyAndUpdateConfig):
        """Runs the experimental tier's config hooks, imported on first use."""

        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            from vllm_torchtpu.models.minimax_m3.experimental.hooks import (
                TPUMiniMaxM3Config,
            )

            TPUMiniMaxM3Config.verify_and_update_model_config(model_config)

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            from vllm_torchtpu.models.minimax_m3.experimental.hooks import (
                TPUMiniMaxM3Config,
            )

            TPUMiniMaxM3Config.verify_and_update_config(vllm_config)

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUMiniMaxM3ConfigHook
    ModelRegistry.register_model(_DSPARK_ARCHITECTURE, _DSPARK_MODEL)
    register_model_runner(_RUNNER, *ARCHITECTURES)
    # DCP up to the TP size (a wide group stores several KV heads per rank).
    # At plugin load, not only from the config hook: the EngineCore rebuilds
    # VllmConfig, and so reruns vLLM's DCP check, without running the hook.
    dcp_architectures.register(*ARCHITECTURES)
    # 4-bit MSA caches (experimental kernels/msa_fp4); the DSpark draft's plain
    # attention caches store fp8.
    register_model_kv_cache_dtype(
        "int4_per_token_head",
        "float8_e4m3fn",
        *ARCHITECTURES,
        _DSPARK_ARCHITECTURE,
    )

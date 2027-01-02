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
"""Runner-side hooks and compile-cache registration for GLM-Loop."""

from __future__ import annotations

from typing import Any

from vllm_torchtpu.runner.model_adapters import ModelHooks, PipelinePhaseDriver

from . import plan


class GlmLoopModelHooks(ModelHooks):
    """Generic ``ModelHooks`` implementation for GLM-Loop on TPU."""

    def on_load(self, runner: Any) -> None:
        """Fold FP8 shared experts into armed paired EP4 MoE ops on PP4."""
        if not plan.value("paired_moe_fold_shared_experts"):
            return
        from .parallel import moe_exchange

        moe_exchange.arm_shared_experts(runner.model)

    def get_pipeline_driver(self, runner: Any) -> PipelinePhaseDriver | None:
        """Install ``FoldedPP4PhaseDriver`` for folded PP4 Prefill."""
        parallel = getattr(runner, "parallel_config", None)
        if int(getattr(parallel, "pipeline_parallel_size", 1)) != 4:
            return None
        from .modeling_prefill_pp4 import GlmLoopPrefillPP4Model
        from .parallel.pp4_driver import FoldedPP4PhaseDriver

        backbone = getattr(getattr(runner, "model", None), "model", None)
        if not isinstance(backbone, GlmLoopPrefillPP4Model):
            return None
        return FoldedPP4PhaseDriver()


def make_hooks(runner: Any) -> ModelHooks:
    """Factory registered via ``register_model_adapter``."""
    del runner
    return GlmLoopModelHooks()


def setup_runner(vllm_config: Any) -> None:
    """Bind the worker's GLM-Loop plan and register its compile cache key."""
    if vllm_config is not None:
        plan.bind(vllm_config)
    register_runtime()


def register_runtime() -> None:
    """Register GLM-Loop's custom-op modules and plan into the compile cache key."""
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    register_compile_cache_key(
        "glm_loop",
        paths=(
            "vllm_torchtpu/models/glm_loop/experimental/ops/gkv_slots.py",
            "vllm_torchtpu/models/glm_loop/experimental/ops/swa_compact.py",
            "vllm_torchtpu/models/glm_loop/experimental/ops/dual_bank_decode.py",
            "vllm_torchtpu/models/glm_loop/experimental/ops/paired_moe.py",
            "vllm_torchtpu/models/glm_loop/experimental/adapter/paired_moe_ops.py",
            "vllm_torchtpu/models/glm_loop/experimental/adapter/decode_ep32_moe_ops.py",
            "vllm_torchtpu/models/glm_loop/experimental/adapter/prefill_pp4_mla.py",
            "vllm_torchtpu/models/glm_loop/experimental/adapter/decode_dcp_mla.py",
            "vllm_torchtpu/models/glm_loop/experimental/parallel/dcp_decode.py",
            "vllm_torchtpu/models/glm_loop/experimental/parallel/moe_exchange.py",
        ),
        env_factors=plan.compile_key_factors,
    )

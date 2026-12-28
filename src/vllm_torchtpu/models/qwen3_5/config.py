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
"""Config hooks of the Qwen3.5 MoE architectures on TPU.

Each hook runs upstream's hook for its architecture, then turns on this
model's default ``--additional-config`` settings with ``setdefault``, so a
value the user passes still wins. Upstream's hooks are imported when the hook
runs: ``register()`` imports this module at plugin load, before vLLM's model
configs may be imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def apply_defaults(vllm_config: VllmConfig) -> None:
    """Direct dispatch of the runner's compiled helper programs
    (``compile_options.CompileOptions.fast_compiled_call``), the lean model
    forward (``lean_aot_forward``), direct calls of single-partition programs
    (``direct_split_call``) and worker CPU pinning (``cpu_pinning``):
    at 4 concurrent decodes the step's host loop, not the device, sets the
    decode period. In-graph RoPE (``rope_in_graph_flag``): the M-RoPE table
    gather and the per-step relayout of its column-major table leave the
    step."""
    additional = cast("dict[str, Any]", vllm_config.additional_config)
    additional.setdefault(cpu_pinning.KEY, True)
    additional.setdefault(rope_in_graph_flag.KEY, True)
    section = additional.setdefault(compile_options.SECTION, {})
    # Any other type is the user's, and compile_options.get rejects it.
    if isinstance(section, dict):
        section.setdefault("fast_compiled_call", True)
        section.setdefault("lean_aot_forward", True)
        section.setdefault("direct_split_call", True)


class TPUQwen3_5MoeForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        from vllm.model_executor.models.config import (
            Qwen3_5ForConditionalGenerationConfig,
        )

        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        apply_defaults(vllm_config)


class TPUQwen3_5MoeForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        from vllm.model_executor.models.config import Qwen3_5ForCausalLMConfig

        Qwen3_5ForCausalLMConfig.verify_and_update_config(vllm_config)
        apply_defaults(vllm_config)

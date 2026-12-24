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
"""GLM-5.4 Loop Transformer support for vLLM TorchTPU (Route A)."""

from vllm_torchtpu.models.vllm.glm_loop.config import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
    TPUGlmLoopConfig,
    register_glm_loop_control_plane,
)
from vllm_torchtpu.models.vllm.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.vllm.glm_loop.layout import (
    GlmLoopLayout,
    GlmLoopPPHop,
    GlmLoopPPPlan,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
    resolve_glm_loop_pp_plan,
)

__all__ = [
    "GlmLoopConfig",
    "GlmLoopKVCacheOptions",
    "GlmLoopLayout",
    "GlmLoopPPHop",
    "GlmLoopPPPlan",
    "GlmLoopTextConfig",
    "GlmLoopVisionConfig",
    "TPUGlmLoopConfig",
    "check_glm_loop_gate_weights",
    "compute_glm_loop_damp_beta",
    "expand_glm_loop_config",
    "register_glm_loop_control_plane",
    "remap_glm_loop_weight_name",
    "resolve_glm_loop_layout",
    "resolve_glm_loop_pp_plan",
]

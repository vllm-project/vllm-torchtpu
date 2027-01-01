# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Checkpoint weight remapping, filtering, and validation for GLM-Loop.

Shared across the generic bring-up backbone, future specialized backbones,
and the GLM-Loop MTP drafter so all parameter trees follow one loading path:
* Skips multimodal ``model.visual.*`` / ``visual.*`` weights for text-only serving.
* Normalizes ``model.language_model.*`` and ``indexers_proj`` checkpoint keys.
* Maps physical layers to expanded effective slots and drops target-side MTP keys.
* Validates that every trained loop damp gate (weight and bias) was loaded.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_torchtpu.models.glm_loop.layout import (
    GlmLoopLayout,
    check_glm_loop_gate_weights,
    normalize_glm_loop_weight_name,
    remap_glm_loop_weight_name,
)


def is_visual_weight(name: str) -> bool:
    """Return True for vision-tower checkpoint keys ignored in text-only mode."""
    return name.startswith("model.visual.") or name.startswith("visual.")


def remap_glm_loop_checkpoint_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    layout: GlmLoopLayout,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Stream physical checkpoint weights remapped into expanded loop slots."""
    for name, tensor in weights:
        if is_visual_weight(name):
            continue
        name = normalize_glm_loop_weight_name(name)
        remapped = remap_glm_loop_weight_name(name, layout)
        if remapped is None:
            continue
        yield remapped, tensor


def load_glm_loop_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    layout: GlmLoopLayout,
) -> set[str]:
    """Load remapped GLM-Loop checkpoint weights into ``module``."""
    loader = AutoWeightsLoader(module)
    return loader.load_weights(remap_glm_loop_checkpoint_weights(weights, layout))


def validate_glm_loop_loaded_weights(
    layout: GlmLoopLayout,
    loaded_weights: Iterable[str],
) -> None:
    """Verify all required GLM-Loop checkpoint parameters were loaded."""
    check_glm_loop_gate_weights(layout, loaded_weights)


def filter_glm_loop_mtp_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Filter and normalize checkpoint weights for ``GlmLoopMTP``."""
    for name, tensor in weights:
        if is_visual_weight(name) or name.startswith("loop_region_gate_"):
            continue
        yield normalize_glm_loop_weight_name(name), tensor

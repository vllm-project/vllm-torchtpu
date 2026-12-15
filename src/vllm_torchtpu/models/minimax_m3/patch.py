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
"""Install `adapter/quantization.py`'s swigluoai_uninterleave handling."""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Guards against double-wrapping if the patch runs more than once (e.g. a
# forked worker that already inherited the patched class).
_PATCHED_ATTR = "_minimax_m3_swigluoai_patched"


def maybe_patch_swigluoai_uninterleave(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    from vllm_torchtpu.models.minimax_m3 import ARCHITECTURES

    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return False

    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
    )
    from vllm_torchtpu.models.minimax_m3.adapter import quantization

    if getattr(VllmUnquantizedFusedMoEMethod, _PATCHED_ATTR, False):
        return None
    # Only this model's layers ever set layer.activation ==
    # "swigluoai_uninterleave" (model.py), so every other architecture
    # running in a different process keeps the unpatched class on main.
    VllmUnquantizedFusedMoEMethod._resolve_tpu_activation = (
        quantization.resolve_tpu_activation
    )
    VllmUnquantizedFusedMoEMethod.process_weights_after_loading = (
        quantization.process_weights_after_loading
    )
    setattr(VllmUnquantizedFusedMoEMethod, _PATCHED_ATTR, True)
    logger.info("Applied TPU patch: MiniMax-M3 swigluoai_uninterleave MoE activation.")
    return None

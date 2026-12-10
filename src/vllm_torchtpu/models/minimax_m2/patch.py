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
"""Install MiniMax-M2's TPU QK norm (`qk_norm.py`) for its architectures."""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def maybe_patch_minimax_m2(model_config: "ModelConfig | None" = None) -> bool | None:
    from vllm_torchtpu.models.minimax_m2.model import ARCHITECTURES

    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return False

    from vllm.model_executor.layers.minimax_rms_norm import rms_norm_tp

    from vllm_torchtpu.models.minimax_m2 import qk_norm

    # The model calls `MiniMaxText01RMSNormTP.forward_qkv` on the class itself,
    # so an out-of-tree subclass would not reach it.
    rms_norm_tp.MiniMaxText01RMSNormTP.forward_qkv = staticmethod(qk_norm.forward_qkv)
    logger.info("Applied TPU patch: MiniMax-M2 QK norm in the TPU graph.")
    return None

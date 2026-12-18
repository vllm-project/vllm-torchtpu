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
"""Rebind Gemma 4's data-parallel vision collectives to isolated helpers so
eager ranks with different image shares pair on TPU."""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_GEMMA4_MM_ARCHITECTURE = "Gemma4ForConditionalGeneration"


# TODO(google-pytorch/torch_tpu#7267): remove once vllm-torchtpu migrates to
# torch_tpu's `spmd_safe`, so the plugin can leave
# TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS at its default everywhere
# it sets it (`src/sitecustomize.py`, `env_override.py` and the test setup),
# or once Gemma 4 always encodes through `MMEncoderManager`: with
# `cudagraph_mm_encoder` off (vLLM's default) it still runs the eager
# `_dp_execute_and_gather`.
def maybe_patch_gemma4_mm_dp_encoder(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    """Rebind `gemma4_mm`'s TP collectives to isolated helpers for Gemma 4 MM.

    Returns `False` for other configs so the hook stays eligible later.
    """
    if model_config is None or model_config.architecture != _GEMMA4_MM_ARCHITECTURE:
        return False

    import vllm.model_executor.models.gemma4_mm as gemma4_mm

    from vllm_torchtpu.distributed.collectives import (
        isolated_all_gather,
        isolated_all_reduce,
    )

    gemma4_mm.tensor_model_parallel_all_reduce = isolated_all_reduce
    gemma4_mm.tensor_model_parallel_all_gather = isolated_all_gather
    logger.info(
        "Applied TPU patch: synchronized collectives for Gemma 4's "
        "data-parallel vision encoder."
    )
    return None

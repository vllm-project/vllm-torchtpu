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
"""Install MiMo-V2's fp8 `store_dtype: mxfp4` support for its architectures."""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.mimo_v2 import ARCHITECTURES

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def maybe_patch_mimo_v2(model_config: "ModelConfig | None" = None) -> bool | None:
    if model_config is None or model_config.architecture not in ARCHITECTURES:
        return False

    from vllm_torchtpu.models.mimo_v2.adapter.quantization import (
        allow_fp8_store_dtype_mxfp4,
    )

    # Before the worker builds the TPU quant config (`get_tpu_quantization_config`
    # in `load_model`), which would reject the checkpoint's store_dtype.
    allow_fp8_store_dtype_mxfp4()
    logger.info("Applied TPU patch: MiMo-V2 fp8 store_dtype=mxfp4 routed experts.")
    return None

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
"""The ``inkling2`` checkpoint format of Inkling-2-Small-MXFP8
(``hf_quant_config.json``), registered as ``inkling2``.

The format and its loaders are Inkling-2-Mini's (``inkling2_mini/quant.py``):
every routed expert is MXFP8, served W8A16 on the TPU FP8 GMM path with the
checkpoint's values (no requantization); every other weight is bf16 (the
router bias and attention-residual queries fp32).
"""

from __future__ import annotations

from vllm_torchtpu.models.inkling2_mini.quant import TPUInkling2LoopQuantConfig
from vllm_torchtpu.models.inkling_2_small.config import INKLING2_QUANT_METHOD
from vllm_torchtpu.models.inkling_2_small.hf_config import INKLING2_ARCHITECTURE


class TPUInkling2QuantConfig(TPUInkling2LoopQuantConfig):
    """Claims checkpoints of ``Inkling2ForConditionalGeneration``."""

    quant_method = INKLING2_QUANT_METHOD
    architecture = INKLING2_ARCHITECTURE

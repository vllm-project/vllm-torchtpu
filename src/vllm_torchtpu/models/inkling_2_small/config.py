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
"""Config checks for the TPU Inkling2 text model (Inkling-2-Small).

Imported by ``register()``, so it imports neither torch nor transformers at
module level.
"""

from __future__ import annotations

from vllm_torchtpu.models.inkling2_mini.config import TPUInkling2LoopConfig

# The quant config's registered name (quant.TPUInkling2QuantConfig, which
# imports JAX).
INKLING2_QUANT_METHOD = "inkling2"


class TPUInkling2Config(TPUInkling2LoopConfig):
    """The Inkling-2-Mini hook's checks, for the plain (non-loop) stack.

    The MXFP8 checkpoint's config.json declares an fp8 stub that
    ``TPUInkling2QuantConfig.override_quantization_method`` already claims
    by architecture, so no stub is mapped here.
    """

    quant_method = INKLING2_QUANT_METHOD
    stub_quant_methods = ()

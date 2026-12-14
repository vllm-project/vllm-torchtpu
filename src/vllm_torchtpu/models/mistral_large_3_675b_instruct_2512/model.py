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
"""Mistral Large 3: served by vLLM's own MistralLarge3ForCausalLM.

vLLM converts the checkpoint's params.json (--config-format mistral) to
a DeepSeek-V3 config and builds MistralLarge3ForCausalLM from it; the TPU
layers come from the shared adapters (MLA attention, NVFP4 linear and MoE),
with the compressed-tensors NVFP4 methods in adapter/quantization/ (see patch.py).
Nothing here imports experimental/.
"""

from . import variants  # noqa: F401  (the supported variants)

ARCHITECTURE = "MistralLarge3ForCausalLM"

# The checkpoint is in Mistral's own format; the vision encoder is not served.
SERVE_ARGS = (
    "--tokenizer-mode",
    "mistral",
    "--config-format",
    "mistral",
    "--load-format",
    "mistral",
    "--language-model-only",
)

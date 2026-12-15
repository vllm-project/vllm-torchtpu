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
"""Mistral Small 4 is vLLM's `PixtralForConditionalGeneration`, served as-is.

Served from Mistral's native files (`--config-format mistral --load-format
mistral`), vLLM maps `params.json` (MLA + MoE with a shared expert) to
`MistralLarge3ForCausalLM`, a `DeepseekV3ForCausalLM`; with
`--language-model-only` the Pixtral vision tower is not built. `patch.py`
installs this model's MLA tuned block sizes and FP8 `kv_b_proj` dequant for
`TEXT_ARCHITECTURES` only.
"""

from vllm.model_executor.models.mistral_large_3 import MistralLarge3ForCausalLM
from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration

__all__ = ["MistralLarge3ForCausalLM", "PixtralForConditionalGeneration"]

# The served text architecture, read from `model_config.hf_text_config` by
# `patch.py`'s gate. Not the top-level `PixtralForConditionalGeneration`
# wrapper, which real Pixtral vision-language checkpoints also resolve to.
TEXT_ARCHITECTURES: tuple[str, ...] = ("MistralLarge3ForCausalLM",)

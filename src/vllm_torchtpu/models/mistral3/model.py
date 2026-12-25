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
"""Mistral 3 checkpoints are vLLM's `Mistral3ForConditionalGeneration`, unchanged.

The text model (`text_config.model_type: ministral3`) is vLLM's
`MistralForCausalLM`; served with `--language-model-only`, the Pixtral vision
tower is not built. The tests in `tests/models/mistral3/` pin what serving
relies on.
"""

# Aliased from the module: the one-line `from ... import` of this class name
# trips GitHub secret scanning (a false "Mistral AI API key" match).
from vllm.model_executor.models import mistral3

Mistral3ForConditionalGeneration = mistral3.Mistral3ForConditionalGeneration

__all__ = ["Mistral3ForConditionalGeneration"]

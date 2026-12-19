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
"""Magistral Small 2509's text model on TPU.

The checkpoint is served by vLLM's own `Mistral3ForConditionalGeneration`:
its language model is vLLM's `MistralForCausalLM`, which runs on
vllm-torchtpu's reference dense path (Ragged Paged Attention for the 40
full-attention layers, XLA matmuls for the projections and the MLP). No block
of this model needs a kernel of its own, so `kernels/` is empty.
"""

ARCHITECTURE = "Mistral3ForConditionalGeneration"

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
"""EXAONE 4.0 (``Exaone4ForCausalLM``): vLLM's model, served unchanged on TPU.

Every block runs on a shared TPU path: the attention layers on the ragged paged
attention backend (sliding window 4096 on three layers in four, NoPE full
attention on the fourth), RoPE in-graph, and the projections, norms and MLP as
XLA ops. A TPU-specific change to this model goes here, so the registration in
``__init__.py`` does not move.
"""

from vllm.model_executor.models.exaone4 import Exaone4ForCausalLM

__all__ = ["Exaone4ForCausalLM"]

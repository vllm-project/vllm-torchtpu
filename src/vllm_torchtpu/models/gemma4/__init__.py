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
"""Gemma 4 model directory.

Gemma 4 runs vLLM's upstream model; this directory holds the TPU patches that
`patch_registry` applies to it (`patch.py`, `vision_attention.py`). It
registers nothing, so it is not listed in `models.MODEL_DIRECTORIES`, and it
stays import-free like every model directory.
"""
